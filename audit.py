from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import mlx.core as mx
from mlx import nn
from mlx.nn.utils import checkpoint as checkpoint_module
from mlx.utils import tree_flatten, tree_map

LEARNING_RATE = 0.01
ATOL = 1e-6
RTOL = 1e-4
Params = TypeVar("Params")


@dataclass
class Step:
    loss: float
    gradients: dict[str, mx.array]
    updated_weights: dict[str, mx.array]


def named_arrays(tree) -> dict[str, mx.array]:
    return {name or "weight": value for name, value in tree_flatten(tree)}


def train_steps(
    initial_weights: Params,
    loss_and_grad: Callable[[Params], tuple[mx.array, Params]],
    count: int = 2,
) -> list[Step]:
    weights = initial_weights
    steps = []
    for _ in range(count):
        loss, gradients = loss_and_grad(weights)
        weights = tree_map(
            lambda weight, gradient: weight - LEARNING_RATE * gradient,
            weights,
            gradients,
        )
        mx.eval(loss, gradients, weights)
        steps.append(Step(loss.item(), named_arrays(gradients), named_arrays(weights)))
    return steps


def compare_arrays(reference: dict[str, mx.array], actual: dict[str, mx.array]) -> dict:
    if reference.keys() != actual.keys():
        raise ValueError("Training runs produced different parameter trees")
    worst_error = 0.0
    mismatches = []
    for name, expected in reference.items():
        observed = actual[name]
        if expected.shape != observed.shape:
            raise ValueError(f"Training runs produced different shapes for {name}")
        error = float(
            mx.max(
                mx.abs(expected.astype(mx.float32) - observed.astype(mx.float32))
            ).item()
        )
        if not math.isfinite(error):
            return {"match": False, "max_abs_error": None, "mismatches": [name]}
        worst_error = max(worst_error, error)
        if not mx.allclose(
            expected.astype(mx.float32),
            observed.astype(mx.float32),
            atol=ATOL,
            rtol=RTOL,
        ).item():
            mismatches.append(name)
    return {
        "match": not mismatches,
        "max_abs_error": worst_error,
        "mismatches": mismatches,
    }


def compare_runs(reference: list[Step], actual: list[Step]) -> dict:
    rows = []
    for index, (expected, observed) in enumerate(
        zip(reference, actual, strict=True), 1
    ):
        gradients = compare_arrays(expected.gradients, observed.gradients)
        weights = compare_arrays(expected.updated_weights, observed.updated_weights)
        loss_match = (
            math.isfinite(expected.loss)
            and math.isfinite(observed.loss)
            and math.isclose(expected.loss, observed.loss, rel_tol=RTOL, abs_tol=ATOL)
        )
        rows.append(
            {
                "step": index,
                "match": gradients["match"] and weights["match"] and loss_match,
                "loss_before_update": {
                    "reference": expected.loss
                    if math.isfinite(expected.loss)
                    else None,
                    "checkpointed": observed.loss
                    if math.isfinite(observed.loss)
                    else None,
                },
                "gradients": gradients,
                "updated_weights": weights,
            }
        )
    return {"match": all(row["match"] for row in rows), "steps": rows}


def audit_shared_weights(include_closure: bool) -> dict:
    mx.random.seed(0)
    inputs = mx.random.normal((8, 32))
    weights = mx.random.normal((32, 32))
    mx.eval(inputs, weights)

    def block(hidden, weight):
        return mx.tanh(hidden @ weight)

    def objective(weight, forward):
        hidden = inputs
        for _ in range(3):
            hidden = forward(hidden, weight)
        return mx.square(hidden).sum()

    reference = train_steps(
        weights, mx.value_and_grad(lambda weight: objective(weight, block))
    )
    explicit_block = mx.checkpoint(block)
    explicit = train_steps(
        weights, mx.value_and_grad(lambda weight: objective(weight, explicit_block))
    )
    results = {"explicit_weights": compare_runs(reference, explicit)}

    if include_closure:

        def closed_over(hidden, weight):
            return mx.checkpoint(lambda value: block(value, weight))(hidden)

        closure = train_steps(
            weights, mx.value_and_grad(lambda weight: objective(weight, closed_over))
        )
        results["closure_weights"] = compare_runs(reference, closure)
    return results


def load_qwen_lora(model_path: Path, layers: int = 1):
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model, tokenizer = load(model_path.resolve())
    if not 1 <= layers <= len(model.layers):
        raise ValueError(f"LoRA layer count must be between 1 and {len(model.layers)}")
    model.freeze()
    mx.random.seed(0)
    linear_to_lora_layers(
        model,
        layers,
        {
            "rank": 4,
            "scale": 4.0,
            "dropout": 0.0,
            "keys": ["self_attn.q_proj", "self_attn.v_proj"],
        },
    )
    if len(named_arrays(model.trainable_parameters())) != 4 * layers:
        raise ValueError(
            "Expected Qwen attention LoRA weights for both q_proj and v_proj"
        )
    return model, tokenizer


def audit_qwen(model_path: Path) -> dict:
    from mlx_lm import __version__ as mlx_lm_version

    model, tokenizer = load_qwen_lora(model_path)
    initial = model.trainable_parameters()
    ids = tokenizer.encode(
        "A model learns by comparing its prediction with the next token. "
        "During training, gradients tell the optimizer how to update each weight.",
        add_special_tokens=False,
    )
    inputs = mx.array([ids[:-1]])
    targets = mx.array([ids[1:]])
    mx.eval(initial, inputs, targets)

    def token_logits():
        return model(inputs)

    def run(forward):
        def loss():
            return nn.losses.cross_entropy(
                forward().astype(mx.float32), targets, reduction="mean"
            )

        calculate = nn.value_and_grad(model, loss)

        def from_weights(weights):
            model.update(weights)
            return calculate()

        return train_steps(initial, from_weights)

    reference = run(token_logits)
    checkpointed = run(checkpoint_module(model, token_logits))
    report = compare_runs(reference, checkpointed)
    report.update(
        model=model_path.name,
        mlx_lm=mlx_lm_version,
        training_tokens=len(ids) - 1,
        trainable_parameters=sum(
            value.size for value in named_arrays(initial).values()
        ),
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check that activation checkpointing preserves MLX training updates."
    )
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--qwen-model", type=Path, help="Optional local Qwen3 MLX checkpoint directory"
    )
    parser.add_argument(
        "--skip-closure",
        action="store_true",
        help="Run only explicit and module checkpoint cases",
    )
    parser.add_argument("--json", type=Path, help="Write the JSON report to this path")
    args = parser.parse_args()
    if args.qwen_model and not (args.qwen_model / "config.json").is_file():
        parser.error(
            "--qwen-model must point to a local model directory containing config.json"
        )

    mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)
    checks = audit_shared_weights(include_closure=not args.skip_closure)
    if args.qwen_model:
        checks["qwen_module_checkpoint"] = audit_qwen(args.qwen_model)

    report = {
        "mlx": mx.__version__,
        "device": args.device,
        "atol": ATOL,
        "rtol": RTOL,
        "learning_rate": LEARNING_RATE,
        "checks": checks,
    }
    rendered = json.dumps(report, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if all(check["match"] for check in checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
