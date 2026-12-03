from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MIB = 1024**2


@dataclass(frozen=True)
class Comparison:
    tokens: int
    baseline_mib: float
    checkpoint_mib: float
    baseline_ms: float
    checkpoint_ms: float
    same_updates: bool

    @property
    def memory_saved(self) -> float:
        return 100 * (1 - self.checkpoint_mib / self.baseline_mib)

    @property
    def time_change(self) -> float:
        return 100 * (self.checkpoint_ms / self.baseline_ms - 1)


def comparisons(report: dict) -> list[Comparison]:
    rows = []
    for run in report["runs"]:
        baseline = run["measurements"]["baseline"]
        checkpoint = run["measurements"]["layer-checkpoint"]
        agreement = run["agreement"]
        rows.append(
            Comparison(
                tokens=run["tokens"],
                baseline_mib=baseline["median_peak_extra_bytes"] / MIB,
                checkpoint_mib=checkpoint["median_peak_extra_bytes"] / MIB,
                baseline_ms=baseline["median_ms"],
                checkpoint_ms=checkpoint["median_ms"],
                same_updates=agreement["loss_match"] and agreement["exact_arrays"],
            )
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Show the recorded MLX checkpoint benchmark."
    )
    parser.add_argument("--report", type=Path, default=ROOT / "m5-benchmark.json")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    rows = comparisons(report)
    if not rows:
        parser.error("the report contains no measurements")
    print(f"Recorded results for {report['model']}")
    print(
        f"{report['lora_layers']} LoRA layers, median of {report['samples_per_mode']} steps per mode\n"
    )
    print(
        f"{'Tokens':>6}  {'Baseline MiB':>12}  {'Checkpoint MiB':>14}  {'Saved':>6}  {'Time change':>11}  Updates"
    )
    for row in rows:
        updates = "identical" if row.same_updates else "different"
        print(
            f"{row.tokens:>6,}  {row.baseline_mib:>12,.1f}  {row.checkpoint_mib:>14,.1f}"
            f"  {row.memory_saved:>5.1f}%  {row.time_change:>+10.1f}%  {updates}"
        )
    return 0 if all(row.same_updates for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
