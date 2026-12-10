# qwen4-ssd

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Platform: Linux and WSL2](https://img.shields.io/badge/platform-Linux%20%7C%20WSL2-lightgrey.svg)

**Run Qwen4-35B-A3B on a 4 GB GPU with 6 GB of RAM.**

qwen4-ssd is an inference engine written in Python and Triton. It keeps the 32 GB model file on an NVMe SSD and
streams experts to the GPU as each token needs them.

| Measured on an RTX 3050 Laptop (4 GB) | |
|---|---|
| Text generation | 7.55 tokens/s |
| Reading a 512-token prompt | 46.8 tokens/s |
| Peak resident RAM | 3.09 GiB (under a 4.25 GiB swapless cap) |
| Peak GPU memory (PyTorch-tracked) | 2.88 GiB |

See [Benchmarks](#benchmarks) for the comparison with `llama.cpp` and how it was measured, and [Accuracy](#accuracy) for what is and isn't verified yet.

## Features

- **SSD streaming:** experts are read with `O_DIRECT` and `io_uring` straight into page-aligned slots from the
  original GGUF, with no repacking.
- **CUDA-graph decode and Conveyor prefill:** decoding replays one CUDA graph per layer; prompt processing reads each
  active expert once per 512-token chunk and runs indexed Triton kernels across its tokens.
- **Expert caching:** exclusive GPU and pinned RAM pools with LFU-with-decay scoring, **Spare slots** for cold decode
  misses, and non-blocking top-k **Lookahead prefetch**.
- **Quantized GPU kernels:** Triton kernels run the file's own Q4_0, Q4_1, Q8_0 and Q6_K formats.
- **Cached checksum verification:** the 32 GB GGUF's SHA-256 is verified on first use and cached by file metadata.

## Requirements

| | |
|---|---|
| Operating system | Linux or WSL2, x86-64 |
| GPU | NVIDIA with 4 GB of memory and a current driver (CUDA required for generation) |
| RAM | 6 GB |
| Storage | NVMe SSD with about 40 GB free, on a filesystem that supports `O_DIRECT`, such as ext4 |
| Software | [uv](https://docs.astral.sh/uv/) and `gcc` (required: it compiles the `io_uring` reader on first use; Debian/Ubuntu: `sudo apt install gcc`) |

On WSL2, keep the model on the Linux filesystem rather than under `/mnt/c`. On a laptop, use mains power: the
reference machine ran at about half speed on battery.

## Quick start

Make sure `uv` and `gcc` are installed (`sudo apt install gcc` on Debian/Ubuntu — `gcc` is required at first run to
compile the `io_uring` reader), then install:

```bash
git clone https://github.com/kiranscript/Qwen4-35B-in-python.git
cd Qwen4-35B-in-python
uv sync
```

Estimate your speed before downloading the model:

```bash
uv run qwen4-ssd bench-ssd
```

This measures your SSD, but assumes the GPU speed of an RTX 3050 Laptop.

Generate text. The first run downloads the 32 GB model:

```bash
uv run qwen4-ssd generate -p "Explain in three sentences why the sky is blue." --no-thinking
```

Chat over several turns. In a chat, `/reset` clears the conversation and `/exit` quits:

```bash
uv run qwen4-ssd chat
```

## Options

Common options for `qwen4-ssd generate` and `chat`:

| Option | Default | Description |
|---|---|---|
| `--no-thinking` | off | Answer directly, without a reasoning step |
| `--max-tokens` | 256 | Maximum length of a reply |
| `--max-context` | 8192 | Maximum length of the conversation, in tokens |
| `--temp` | 0.0 | Sampling temperature; 0 always picks the most likely token |
| `--no-prefetch` | off | Disable Lookahead prefetch of next-layer experts |
| `--prefetch-k` | 6 | How many of the next layer's most likely experts prefetch reads (never more than a token routes to) |
| `--vram-cache-mb`, `--ram-cache-mb` | automatic | Cache sizes in MiB |
| `--stats` | off | Print speed, cache and memory statistics |

Run `uv run qwen4-ssd generate --help` for the full list.

## How it works

Qwen4-35B-A3B is a mixture-of-experts model. Each of its 40 layers has 256 experts, and each token uses 8 of them.
Most of the file can therefore stay on disk:

| Part of the model | Size | Location |
|---|---|---|
| Experts | 18.66 GB | SSD, with the most-used cached in GPU memory and RAM |
| Per-layer embedding table | 11.52 GB | SSD, with 16 small rows read per token |
| Core layers | 1.94 GB | GPU, except the token embedding, which is in RAM |
| Speculative-decoding head | 0.03 GB | SSD (not used) |

```mermaid
flowchart LR
    SSD["NVMe SSD<br/>original GGUF"] -->|"io_uring + O_DIRECT"| RAM["Pinned RAM cache"]
    RAM --> GPU["VRAM bank<br/>(bank + Spare slots)"]
    SSD -->|"Conveyor prefill"| STAGING["GPU staging buffer"]
    GPU --> KERNELS["Triton kernels"]
    STAGING --> KERNELS
```

Without caching, each token would read 320 experts, or 568 MB. Exclusive GPU and RAM pools keep the experts used most
often (scoring by LFU with an 8-token decay half-life). During decoding, cold misses run from **Spare slots** in the
**VRAM bank** without evicting hotter experts, while Lookahead prefetch overlaps next-layer `O_DIRECT` reads into RAM.
During **Conveyor prefill**, active experts stream once per layer through GPU **Staging buffers**.

<details>
<summary>GPU and RAM budget</summary>

GPU memory on a 4 GiB card (`1,804 KiB` per expert slot):

| Use | MiB |
|---|---|
| Core layers | 1,620 |
| Attention cache (10 sparse-attention layers, FP32) | 330 at `8192` ctx (186 at `4608`) |
| Recurrent state (30 DeltaNet layers) | 63 |
| Staging buffer (16 slots, prefill) | 28 |
| Spare slots (16 slots, decode misses) | 28 |
| Reserved for CUDA and temporary data | 350 |
| Expert cache (remainder of free VRAM) | fills available budget |

Without a cgroup memory limit the RAM cache uses at most a quarter of your RAM or of 6 GiB, whichever is smaller. Under
a cgroup limit of 6 GiB or less (such as the Headline benchmark's 4.25 GiB cap) it fills the limit minus a 2.05 GiB
reserve for the rest of the process and the prefill landing slots, leaving about 2.17 GiB for the RAM cache under
4.25 GiB.

</details>

Design decisions are recorded in [docs/adr](docs/adr/), and terms are defined in the [glossary](GLOSSARY.md).

## Benchmarks

Headline benchmark over eight committed real chat prompts (128 greedy tokens each, cold expert cache per prompt, 4,608
maximum context, 4.25 GiB swapless cgroup cap, mains power). Higher tokens/s is better.

| Engine | Text generation (mean) | Peak VRAM | Peak resident RAM |
|---|---|---|---|
| **qwen4-ssd** (default: half-life 8, `prefetch_k=6`) | **7.55 tokens/s** | 2.88 GiB *(PyTorch-tracked)* | **3.09 GiB** |
| `llama.cpp` Tuned baseline (layers 0–2 experts on GPU) | 2.73 tokens/s | 3.17 GiB (3.40 GB) *(whole-GPU)* | 4.15 GiB (4.45 GB) |
| `llama.cpp` Baseline (all experts on CPU) | 1.76 tokens/s | 2.28 GiB (2.45 GB) *(whole-GPU)* | 4.06 GiB (4.36 GB) |

- **Generation:** `qwen4-ssd` is about **2.8×** faster than the tuned `llama.cpp` baseline and about **4.3×** faster
  than the `llama.cpp` baseline. During decode, 51.2% of expert lookups hit VRAM, 22.4% hit RAM, and 26.3% read from
  NVMe at 1.18 GB/s.
- **Prompt reading (`bench.prefill`):** `qwen4-ssd` reads a 512-token prompt (`pp512`) at **46.8 tokens/s** (mean of
  3 runs: 43.7, 48.6, 48.6 tokens/s) and reaches first token on the eight short prompts in **4.10 s** on average
  (3.15–5.96 s). Prompt reading was not measured on `llama.cpp` under this 4.25 GiB real-prompt setup, so no
  prompt-speed ratio against `llama.cpp` is reported.

<details>
<summary>Per-prompt decode speeds (tokens/s)</summary>

| Prompt (prompt tokens) | qwen4-ssd | llama.cpp Tuned | llama.cpp Baseline |
|---|---|---|---|
| `coding` (47) | 5.35 | 2.07 | 1.31 |
| `story` (41) | 8.64 | 3.31 | 2.00 |
| `science_explanation` (42) | 7.72 | 2.77 | 1.89 |
| `maths` (60) | 7.33 | 2.70 | 1.75 |
| `non_english` (47) | 9.29 | 3.71 | 2.71 |
| `multi_turn_dialogue` (115) | 7.99 | 2.98 | 1.61 |
| `summarise_paragraph` (157) | 7.19 | 2.50 | 1.49 |
| `reasoning_puzzle` (80) | 6.92 | 1.83 | 1.34 |
| **Mean** | **7.55** | **2.73** | **1.76** |

</details>

### Method

- **Hardware:** RTX 3050 Laptop (4 GB), Intel i5-13420H, WSL2 with 6 GB of RAM, mains power.
- **Memory:** all runs ran inside a systemd user cgroup capped at 4.25 GiB (`MemoryMax=4352M`, `MemorySwapMax=0`).
  Peak RSS for `llama.cpp` includes touched `mmap`'d pages; `llama.cpp` GPU figures are whole-GPU device readings,
  whereas `qwen4-ssd` reports PyTorch's tracked peak allocation (`torch.cuda.max_memory_allocated`).
- **Caches:** `qwen4-ssd` starts each prompt with an empty expert cache; `llama.cpp` starts each prompt with the model
  dropped from the OS page cache.
- **`llama.cpp` settings:** bare `llama.cpp` defaults failed with CUDA OOM allocating 18,947 MiB on the 4 GiB card, so
  the **Baseline** puts all routed experts on CPU (`-ngl 99 -fa 1 -ctk f16 -ctv f16 -lzm auto -ot "\.ffn_(gate|up|down)_exps\.weight=CPU"`),
  and the **Tuned baseline** keeps layers 0–2 experts on GPU (`-ot "blk\.([3-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight=CPU"`).

Raw reports: [headline defaults](bench/reports/headline-defaults-25.json),
[v0.2 starting baseline](bench/reports/headline-baseline.json),
[llama.cpp baseline](bench/reports/llama-baseline.json),
[llama.cpp tuned](bench/reports/llama-tuned.json),
[prefill after #26](bench/reports/prefill-after-26.json),
and the [half-life/prefetch sweeps](bench/reports/sweep-25/summary.md) ([part 2](bench/reports/sweep-25b/summary.md)).

### Reproducing

All headline and prefill benchmarks take the GPU lock and launch their own 4.25 GiB swapless cgroup:

```bash
uv run python -m bench.headline --out bench-headline.json
uv run python -m bench.prefill --out bench-prefill.json
uv run python -m bench.llama_headline --baseline --out bench-llama-baseline.json
uv run python -m bench.llama_headline --tuned --out bench-llama-tuned.json
```

The `llama.cpp` runs require `g++` and a CUDA build of `llama.cpp` in `~/opt/llama.cpp` (or `--llama-cpp-dir`).

## Accuracy

Free-running perplexity and KL divergence against `llama.cpp` on `wikitext-2` (`uv run python -m bench.ppl_kl`, issue
#28) and the full 35B gate rerun (`#30`) are **still pending**. Until those measurements complete, this release makes
no full-model quality or parity claim against `llama.cpp`.

What is verified in v0.2:

- **Headline token identity:** across all eight Headline benchmark prompts (128 greedy tokens each), v0.2's default
  fast path ([headline-defaults-25](bench/reports/headline-defaults-25.json)) produced the exact same token IDs as the
  pre-speedup v0.2 baseline ([headline-baseline](bench/reports/headline-baseline.json)).
- **Automated tiny-model and kernel tests:** the test suite checks `Tiny config` FP32 outputs against Hugging Face
  `transformers`, checks quantized Triton kernels (`Q4_0`, `Q4_1`, `Q8_0`, `Q6_K`) against PyTorch dequantization, and
  checks CUDA-graph decode, Conveyor prefill, exclusive caching, and Lookahead prefetch against the eager PyTorch
  reference in [tests/eager_reference.py](tests/eager_reference.py).

See [ADR-0006](docs/adr/0006-local-three-tier-parity-and-benchmark-rules.md) and
[ADR-0007](docs/adr/0007-headline-claim-definitions.md) for the full parity and measurement criteria.

## Limitations

- Prompt reading is limited by SSD reads (46.8 tokens/s on `pp512`, about 4.1 s average TTFT on short prompts).
- The `qwen4_ssd` package is 6,808 code lines of Python and Triton and 153 lines of C, against the ~2,000 / 150 target
  tracked for v0.3 (`#27`).
- Free-running output quality against `llama.cpp` (`#28`) has not been measured yet.
- It supports one model file (`Qwen4-35B-A3B-Q4_0.gguf`) and text only.
- It requires an NVIDIA GPU (CUDA) and `gcc` on Linux or WSL2.
- It has been benchmarked on one machine.

## Model file

qwen4-ssd downloads this file, verifies its SHA-256 checksum on first use, and caches the verified result by device,
inode, size, and modification time:

| | |
|---|---|
| Repository | [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) |
| File | `Qwen4-35B-A3B-Q4_0.gguf` (32,171,284,768 bytes) |
| Revision | `beca70cfdea28322e3ed11e224848936fb0ccfc6` |
| SHA-256 | `5e11353aa0d491b399c67f6a27faec40574f33d85c8c6359a3fe1951c541f196` |

## Development

```bash
uv run pytest
uv run ruff check qwen4_ssd bench tests
uv run mypy qwen4_ssd bench
```

The tests don't need the 32 GB model. The engine is 6,808 lines of Python and Triton and 153 lines of C, not counting
blank lines, comments, docstrings, tests or the benchmark tool (`bench/`). `uv run python -m bench.lines` prints the
current count.

## License

The code is available under the [MIT License](LICENSE). The model is downloaded separately and has its own license.
