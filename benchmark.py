from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_map

from audit import (
    ATOL,
    LEARNING_RATE,
    RTOL,
    compare_arrays,
    load_qwen_lora,
    named_arrays,
)

MODES = ("baseline", "layer-checkpoint")
MODEL_ID = "mlx-community/Qwen3-0.6B-4bit"
MODEL_REVISION = "73e3e38d981303bc594367cd910ea6eb48349da8"
TEXT = (
    "A model predicts the next token from its context. Training updates parameters using gradients. "
    "A checkpoint keeps fewer intermediate activations and recomputes them during backpropagation. "
)


def measure_step(
    model_path: Path,
    tokens: int,
    layers: int,
    samples: int,
    mode: str,
    cache_file: Path,
) -> dict:
    from mlx_lm import __version__ as mlx_lm_version
    from mlx_lm.tuner.trainer import grad_checkpoint

    mx.set_default_device(mx.gpu)
    model, tokenizer = load_qwen_lora(model_path, layers)
    if mode == "layer-checkpoint":
        # MLX-LM changes the layer class. Each mode runs in a fresh process.
        grad_checkpoint(model.layers[0])

    encoded = tokenizer.encode(TEXT, add_special_tokens=False)
    sequence = (encoded * math.ceil((tokens + 1) / len(encoded)))[: tokens + 1]
    inputs, labels = mx.array([sequence[:-1]]), mx.array([sequence[1:]])
    initial = model.trainable_parameters()
    mx.eval(model.parameters(), inputs, labels)

    def loss_fn():
        logits = model(inputs).astype(mx.float32)
        return nn.losses.cross_entropy(logits, labels, reduction="mean")

    calculate = nn.value_and_grad(model, loss_fn)

    def training_step():
        loss, gradients = calculate()
        updated = tree_map(
            lambda weight, gradient: weight - LEARNING_RATE * gradient,
            initial,
            gradients,
        )
        mx.eval(loss, gradients, updated)
        mx.synchronize()
        return loss, gradients, updated

    training_step()
    timings = []
    peaks = []
    for index in range(samples):
        model.update(initial)
        mx.synchronize()
        resident = mx.get_active_memory()
        mx.reset_peak_memory()
        started = perf_counter()
        loss, gradients, updated = training_step()
        timings.append((perf_counter() - started) * 1000)
        peaks.append(mx.get_peak_memory() - resident)
        if index + 1 < samples:
            del loss, gradients, updated

    arrays = {
        f"gradient:{name}": value for name, value in named_arrays(gradients).items()
    }
    arrays.update(
        {f"weight:{name}": value for name, value in named_arrays(updated).items()}
    )
    mx.savez(str(cache_file), **arrays)
    return {
        "mlx": mx.__version__,
        "mlx_lm": mlx_lm_version,
        "loss": loss.item(),
        "trainable_parameters": sum(
            value.size for value in named_arrays(initial).values()
        ),
        "samples_ms": timings,
        "samples_peak_extra_bytes": peaks,
        "median_ms": median(timings),
        "median_peak_extra_bytes": median(peaks),
    }


def run_benchmark(model: Path, lengths: list[int], layers: int, samples: int) -> dict:
    runs = []
    for index, length in enumerate(lengths):
        with TemporaryDirectory(prefix="mlx-checkpoint-") as directory:
            root = Path(directory)
            measurements = {}
            for mode in MODES if index % 2 == 0 else MODES[::-1]:
                cache_file = root / f"{mode}.npz"
                process = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        str(model),
                        "--tokens",
                        str(length),
                        "--layers",
                        str(layers),
                        "--samples",
                        str(samples),
                        "--worker",
                        mode,
                        "--arrays",
                        str(cache_file),
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                    check=True,
                )
                measurements[mode] = json.loads(process.stdout)

            baseline = measurements["baseline"]
            checkpointed = measurements["layer-checkpoint"]
            expected = mx.load(str(root / "baseline.npz"))
            observed = mx.load(str(root / "layer-checkpoint.npz"))
            agreement = compare_arrays(expected, observed)
            agreement["loss_match"] = math.isclose(
                baseline["loss"], checkpointed["loss"], rel_tol=RTOL, abs_tol=ATOL
            )
            agreement["exact_arrays"] = agreement["max_abs_error"] == 0.0
            runs.append(
                {"tokens": length, "measurements": measurements, "agreement": agreement}
            )
    return {
        "model": model.name,
        "lora_layers": layers,
        "samples_per_mode": samples,
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure the memory and runtime cost of MLX-LM layer checkpointing."
    )
    parser.add_argument(
        "model", nargs="?", type=Path, help="Local Qwen3 MLX checkpoint directory"
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=[128, 512])
    parser.add_argument(
        "--layers",
        type=int,
        default=8,
        help="Number of trailing decoder layers with LoRA adapters",
    )
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument(
        "--json", type=Path, help="Write the benchmark report to this file"
    )
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--arrays", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.model is not None and not (args.model / "config.json").is_file():
        parser.error(
            "model must be a local checkpoint directory containing config.json"
        )
    if min(*args.tokens, args.layers, args.samples) < 1:
        parser.error("token counts, layer count, and sample count must be positive")

    if args.worker:
        if args.model is None or args.arrays is None or len(args.tokens) != 1:
            parser.error(
                "a worker needs a local model, one token count, and an array output path"
            )
        report = measure_step(
            args.model,
            args.tokens[0],
            args.layers,
            args.samples,
            args.worker,
            args.arrays,
        )
        print(json.dumps(report, allow_nan=False))
        return 0

    model = args.model
    if model is None:
        from huggingface_hub import snapshot_download

        model = Path(
            snapshot_download(
                MODEL_ID,
                revision=MODEL_REVISION,
                token=False,
                allow_patterns=["*.safetensors", "*.json", "merges.txt"],
            )
        )
    report = run_benchmark(model, args.tokens, args.layers, args.samples)
    if args.model is None:
        report.update(model=MODEL_ID, model_revision=MODEL_REVISION)
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return (
        0
        if all(
            row["agreement"]["match"] and row["agreement"]["loss_match"]
            for row in report["runs"]
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
