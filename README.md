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
