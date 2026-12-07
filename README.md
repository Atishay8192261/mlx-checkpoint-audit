# MLX Checkpoint Audit

On an Apple M5 with 24 GB of unified memory, decoder-layer checkpointing cut the extra peak memory for a 512-token Qwen3 LoRA step by **17.5%**. The median step was **8.8% slower**, and the loss, gradients, and updated weights matched exactly.

![Grouped bars showing peak memory and training step time with and without checkpointing. Checkpointing saves memory at all three tested lengths.](assets/m5-benchmark.png)

## Quick demo

```sh
python3 demo.py
```

This displays the recorded results using Python's standard library.

## Run the benchmark on Apple Silicon

With [uv](https://docs.astral.sh/uv/) installed, run this from the checkout. The first run downloads the [pinned Qwen3 checkpoint](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8).

```sh
uv run --python 3.12 --with-requirements requirements-mac.txt python benchmark.py \
  --tokens 128 512 1024 --samples 5 --json benchmark.json
```

To use a local checkpoint, pass its directory immediately after `benchmark.py`.

## Measured results

| Tokens | Peak without | Peak with | Time without | Time with |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 384.4 MiB | 343.3 MiB | 51.0 ms | 59.3 ms |
| 512 | 1,507.2 MiB | 1,243.6 MiB | 215.7 ms | 234.6 ms |
| 1,024 | 2,984.4 MiB | 2,502.9 MiB | 486.8 ms | 492.3 ms |

The model is Qwen3-0.6B 4-bit with rank-4 adapters on the query and value projections of its last eight layers. Each mode starts in a fresh process. After a warm-up, five training steps start from the same weights and input tokens. The table reports medians. Peak memory is extra active MLX memory above the start of a step. The 128-token timings varied the most between samples.

The measured run used macOS 26.6.2, MLX 0.32.5, and MLX-LM `0.32.3.dev8+g0d4d3d04f`. [Raw measurements](m5-benchmark.json)

## Choose a checkpoint plan for a memory budget

Compare the default modes with checkpointing only the last four or eight decoder layers:

```sh
uv run --python 3.12 --with-requirements requirements-mac.txt python benchmark.py \
  --tokens 1024 --checkpoint-layers 4 8 --samples 7 --peak-budget-mib 3100
```

`fastest_under_budget` selects the tested mode with the lowest median step time among those that match the baseline loss, gradients, and updated weights exactly and fit the budget on every sample. `null` means no tested mode qualified. The budget applies to MLX peak active memory, including the model, while the original benchmark table reports only the extra memory used during the step.

On the M5, at 1,024 tokens and a 3,100 MiB budget, the uncheckpointed step exceeded the budget in all three runs. Checkpointing four layers fit every time and was the fastest qualifying mode in two runs. Full checkpointing won the third. All tested modes produced identical loss, gradients, and updated weights.

| Decoder layers checkpointed | Highest peak across the runs | Median of the run medians |
| ---: | ---: | ---: |
| 0 | 3,304.9 MiB | 474.9 ms |
| 4 | 3,027.8 MiB | 514.7 ms |
| 8 | 2,823.4 MiB | 557.3 ms |
| 28 | 2,871.3 MiB | 549.0 ms |

Each run used seven timed samples per mode and the same pinned Qwen3 checkpoint and eight LoRA layers. [Raw measurements](m5-checkpoint-budget.json)

## Reproduce the gradient bug

```sh
uv run --python 3.12 --with mlx==0.32.5 python audit.py
```

The audit compares two training steps with and without checkpointing. With MLX 0.32.5 on the M5, capturing a shared weight in a checkpointed closure changed the gradient even though the initial loss matched. The first step's maximum gradient error was `21.8300`. Passing the weight explicitly gave an exact match. The command exits with status `1` when it detects a mismatch. [Upstream issue](https://github.com/ml-explore/mlx/issues/4914) · [Raw audit results](m5-results.json)

The audit also accepts `--qwen-model` for a local Qwen3 checkpoint. With `mlx-lm` installed, it checks two LoRA updates using MLX's module checkpoint wrapper.

## Development

```sh
python3 -m unittest discover -s tests
uv run --python 3.12 --with matplotlib python plot_benchmark.py
```
