from __future__ import annotations

import json

from matplotlib import pyplot as plt

from demo import ROOT, comparisons

BASELINE = "#344966"
CHECKPOINT = "#087E75"
INK = "#19263A"


def main() -> None:
    report = json.loads((ROOT / "m5-benchmark.json").read_text(encoding="utf-8"))
    rows = comparisons(report)
    positions = list(range(len(rows)))
    fig, panels = plt.subplots(1, 2, figsize=(12, 5.3), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.21, top=0.73, wspace=0.20)
    fig.text(
        0.10,
        0.92,
        "Checkpointing Qwen3 LoRA on Apple M5",
        fontsize=22,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.10,
        0.85,
        "24 GB unified memory · Qwen3 0.6B 4-bit · 8 LoRA layers · 5 warmed samples per mode",
        fontsize=11,
        color=INK,
    )

    metrics = (
        (
            "Peak memory added by the step (MiB)",
            [row.baseline_mib for row in rows],
            [row.checkpoint_mib for row in rows],
        ),
        (
            "Training step time (ms)",
            [row.baseline_ms for row in rows],
            [row.checkpoint_ms for row in rows],
        ),
    )
    for panel, (label, baseline, checkpoint) in zip(panels, metrics, strict=True):
        reference = panel.barh(
            [pos - 0.16 for pos in positions],
            baseline,
            height=0.26,
            color=BASELINE,
            label="Without checkpointing",
        )
        measured = panel.barh(
            [pos + 0.16 for pos in positions],
            checkpoint,
            height=0.26,
            color=CHECKPOINT,
            label="With checkpointing",
        )
        panel.bar_label(
            reference,
            labels=[f"{value:,.1f}" for value in baseline],
            padding=5,
            fontsize=9,
            color=INK,
        )
        panel.bar_label(
            measured,
            labels=[f"{value:,.1f}" for value in checkpoint],
            padding=5,
            fontsize=9,
            color=INK,
        )
        panel.set_xlabel(label, color=INK, fontsize=11)
        panel.set_xlim(0, 1.23 * max(*baseline, *checkpoint))
        panel.set_axisbelow(True)
        panel.xaxis.grid(True, color="#D9E2EB", linewidth=0.7)
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.spines["bottom"].set_color("#BCCAD7")
        panel.tick_params(axis="both", colors=INK, length=0, labelsize=10)

    panels[0].set_yticks(positions, [f"{row.tokens:,} tokens" for row in rows])
    panels[0].invert_yaxis()
    fig.legend(
        *panels[0].get_legend_handles_labels(),
        loc="lower left",
        bbox_to_anchor=(0.10, 0.065),
        ncols=2,
        frameon=False,
        fontsize=10,
        labelcolor=INK,
        borderaxespad=0,
    )
    target = ROOT / "assets" / "m5-benchmark.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
