from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx
from mlx import nn
from mlx.nn.utils import checkpoint as checkpoint_module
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
TAIL_MODE = "tail-checkpoint"
MIB = 1024 * 1024
MODEL_ID = "mlx-community/Qwen3-0.6B-4bit"
MODEL_REVISION = "73e3e38d981303bc594367cd910ea6eb48349da8"
TEXT = (
    "A model predicts the next token from its context. Training updates parameters using gradients. "
    "A checkpoint keeps fewer intermediate activations and recomputes them during backpropagation. "
)


def checkpoint_decoder_tail(layers: list[nn.Module], count: int) -> None:
    if not 1 <= count <= len(layers):
        raise ValueError(f"Checkpoint layer count must be between 1 and {len(layers)}")

    calls = defaultdict(dict)
    for layer in layers[-count:]:
        calls[type(layer)][id(layer)] = checkpoint_module(layer, layer.__call__)

    def dispatch(original, selected):
        def call(layer, *args, **kwargs):
            checkpointed = selected.get(id(layer))
            if checkpointed is None:
                return original(layer, *args, **kwargs)
            return checkpointed(*args, **kwargs)

        return call

    # __call__ is looked up on the class. Dispatch by instance in this worker.
    for layer_type, selected in calls.items():
        layer_type.__call__ = dispatch(layer_type.__call__, selected)


def measure_step(
    model_path: Path,
    tokens: int,
    layers: int,
    samples: int,
    mode: str,
    cache_file: Path,
    checkpoint_layers: int = 0,
) -> dict:
    from mlx_lm import __version__ as mlx_lm_version
    from mlx_lm.tuner.trainer import grad_checkpoint

    mx.set_default_device(mx.gpu)
    model, tokenizer = load_qwen_lora(model_path, layers)
    if mode == "layer-checkpoint":
        # MLX-LM changes the layer class. Each mode runs in a fresh process.
        grad_checkpoint(model.layers[0])
        checkpoint_layers = len(model.layers)
    elif mode == TAIL_MODE:
        checkpoint_decoder_tail(model.layers, checkpoint_layers)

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
    active_peaks = []
    for index in range(samples):
        model.update(initial)
        mx.synchronize()
        resident = mx.get_active_memory()
        mx.reset_peak_memory()
        started = perf_counter()
        loss, gradients, updated = training_step()
        timings.append((perf_counter() - started) * 1000)
        active_peaks.append(mx.get_peak_memory())
        peaks.append(active_peaks[-1] - resident)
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
        "samples_peak_active_bytes": active_peaks,
        "checkpointed_layers": checkpoint_layers,
        "median_ms": median(timings),
        "median_peak_extra_bytes": median(peaks),
    }


def run_benchmark(
    model: Path,
    lengths: list[int],
    layers: int,
    samples: int,
    checkpoint_layers: Sequence[int] = (),
    budget_bytes: int | None = None,
) -> dict:
    modes = {mode: (mode, 0) for mode in MODES}
    modes.update({f"tail-{count}": (TAIL_MODE, count) for count in checkpoint_layers})
    runs = []
    for index, length in enumerate(lengths):
        with TemporaryDirectory(prefix="mlx-checkpoint-") as directory:
            root = Path(directory)
            measurements = {}
            order = list(modes) if index % 2 == 0 else list(reversed(modes))
            for label in order:
                mode, count = modes[label]
                cache_file = root / f"{label}.npz"
                tail_args = ["--checkpoint-layers", str(count)] if count else []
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
                        *tail_args,
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                    check=True,
                )
                measurements[label] = json.loads(process.stdout)

            baseline = measurements["baseline"]
            expected = mx.load(str(root / "baseline.npz"))
            agreements = {}
            for label, measurement in measurements.items():
                if label == "baseline":
                    continue
                observed = mx.load(str(root / f"{label}.npz"))
                agreement = compare_arrays(expected, observed)
                agreement["loss_match"] = math.isclose(
                    baseline["loss"], measurement["loss"], rel_tol=RTOL, abs_tol=ATOL
                )
                agreement["exact_arrays"] = agreement["max_abs_error"] == 0.0
                agreements[label] = agreement
            result = {
                "tokens": length,
                "measurements": measurements,
                "agreement": agreements["layer-checkpoint"],
                "agreement_by_mode": agreements,
            }
            if budget_bytes is not None:
                eligible = [
                    label
                    for label, measurement in measurements.items()
                    if max(measurement["samples_peak_active_bytes"]) <= budget_bytes
                    and measurement["loss"] == baseline["loss"]
                    and (label == "baseline" or agreements[label]["exact_arrays"])
                ]
                result["peak_active_budget_bytes"] = budget_bytes
                result["fastest_under_budget"] = min(
                    eligible,
                    key=lambda label: measurements[label]["median_ms"],
                    default=None,
                )
            runs.append(result)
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
        "--checkpoint-layers",
        type=int,
        nargs="+",
        default=[],
        help="Also benchmark checkpointing each given count of trailing decoder layers",
    )
    parser.add_argument(
        "--peak-budget-mib",
        type=int,
        help="Select the fastest exact mode whose measured peak active MLX memory fits",
    )
    parser.add_argument(
        "--json", type=Path, help="Write the benchmark report to this file"
    )
    parser.add_argument("--worker", choices=(*MODES, TAIL_MODE), help=argparse.SUPPRESS)
    parser.add_argument("--arrays", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.model is not None and not (args.model / "config.json").is_file():
        parser.error(
            "model must be a local checkpoint directory containing config.json"
        )
    if min(*args.tokens, args.layers, args.samples) < 1:
        parser.error("token counts, layer count, and sample count must be positive")
    if any(count < 1 for count in args.checkpoint_layers):
        parser.error("checkpoint layer counts must be positive")
    if args.peak_budget_mib is not None and args.peak_budget_mib < 1:
        parser.error("the peak budget must be positive")

    if args.worker:
        if args.model is None or args.arrays is None or len(args.tokens) != 1:
            parser.error(
                "a worker needs a local model, one token count, and an array output path"
            )
        if len(args.checkpoint_layers) != (1 if args.worker == TAIL_MODE else 0):
            parser.error(
                "a tail checkpoint worker needs exactly one checkpoint layer count"
            )
        report = measure_step(
            args.model,
            args.tokens[0],
            args.layers,
            args.samples,
            args.worker,
            args.arrays,
            (args.checkpoint_layers or [0])[0],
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
    report = run_benchmark(
        model,
        args.tokens,
        args.layers,
        args.samples,
        args.checkpoint_layers,
        args.peak_budget_mib * MIB if args.peak_budget_mib is not None else None,
    )
    if args.model is None:
        report.update(model=MODEL_ID, model_revision=MODEL_REVISION)
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return (
        0
        if all(
            agreement["match"] and agreement["loss_match"]
            for row in report["runs"]
            for agreement in row["agreement_by_mode"].values()
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
