# qwen4-ssd

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Platform: Linux and WSL2](https://img.shields.io/badge/platform-Linux%20%7C%20WSL2-lightgrey.svg)

**Run Qwen4-35B-A3B on a 4 GB GPU with 6 GB of RAM.**

qwen4-ssd is an inference engine written in Python and Triton. It keeps the 32 GB model file on an NVMe SSD and
streams experts to the GPU as each token needs them.

| Measured on an RTX 3050 Laptop (4 GB) | |
|---|---|
| Text generation | 2.2 tokens/s |
| Reading a 512-token prompt | 39 tokens/s, 1.7× llama.cpp |
| Peak resident RAM | 3.0 GiB |

See [Benchmarks](#benchmarks) for the full comparison and how it was measured.

## Features

- **SSD streaming:** experts are read with `O_DIRECT` and `io_uring` from the original GGUF, with no repacking.
- **Expert caching:** the most-used experts stay in GPU memory and RAM.
- **Fast prompt processing:** each expert is read once per 512-token chunk and shared by all its tokens.
- **Quantized GPU kernels:** Triton kernels run the file's own Q4_0, Q4_1, Q8_0 and Q6_K formats.
- **Accuracy checks:** the built-in benchmark reports speeds only if its [accuracy checks](#accuracy) pass.

## Requirements

| | |
|---|---|
| Operating system | Linux or WSL2, x86-64 |
| GPU | NVIDIA with 4 GB of memory and a current driver |
| RAM | 6 GB |
| Storage | NVMe SSD with about 40 GB free, on a filesystem that supports `O_DIRECT`, such as ext4 |
| Software | [uv](https://docs.astral.sh/uv/) and `gcc` (it builds the small io_uring reader on first use; Debian/Ubuntu: `sudo apt install gcc`) |

On WSL2, keep the model on the Linux filesystem rather than under `/mnt/c`. On a laptop, use mains power: the
reference machine ran at about half speed on battery.

## Quick start

Install:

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

Leave out `-p` to start a chat. In a chat, `/reset` clears the conversation and `/exit` quits.

## Options

Common options for `qwen4-ssd generate`:

| Option | Default | Description |
|---|---|---|
| `--no-thinking` | off | Answer directly, without a reasoning step |
| `--max-tokens` | 256 | Maximum length of a reply |
| `--max-context` | 8192 | Maximum length of the conversation, in tokens |
| `--temp` | 0.0 | Sampling temperature; 0 always picks the most likely token |
| `--no-prefetch` | off | Don't load experts early; [slightly faster](#cache-policy-and-prefetch) in our tests |
| `--prefetch-k` | 5 | How many of the next layer's most likely experts prefetch reads (never more than a token routes to) |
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
    SSD["NVMe SSD<br/>original GGUF"] -->|"io_uring + O_DIRECT"| HOST["Pinned host buffers"]
    HOST --> RAM["RAM cache"]
    HOST --> GPU["GPU cache and<br/>staging buffer"]
    RAM --> GPU
    GPU --> KERNELS["Triton kernels"]
```

Without caching, each token would read 320 experts, or 568 MB. The caches keep the experts used most often, and
experts needed only once go through a staging buffer so they don't push out busier ones.

<details>
<summary>GPU and RAM budget</summary>

GPU memory with `--max-context 8192`:

| Use | MiB |
|---|---|
| Core layers | 1,620 |
| Attention cache (10 sparse-attention layers, FP32) | 330 |
| Recurrent state (30 DeltaNet layers) | 63 |
| Staging buffer (16 experts) | 28 |
| Expert cache (443 experts) | 775 |
| Reserved for CUDA and temporary data | about 350 |

A shorter context leaves more room for experts: 530 fit with `--max-context 4608`.

Without a cgroup memory limit the RAM cache uses at most a quarter of your RAM or of 6 GiB, whichever is smaller. Under
a cgroup limit of 6 GiB or less (the Headline benchmark's 4.25 GiB cap) it fills the limit minus a 2.05 GiB reserve for
the rest of the process, about 2.2 GiB under 4.25 GiB.

</details>

Design decisions are recorded in [docs/adr](docs/adr/), and terms are defined in the [glossary](GLOSSARY.md).

## Benchmarks

Median tokens/s over 3 runs. Higher is better.

| Test | qwen4-ssd | qwen4-ssd, no prefetch | llama.cpp, experts on CPU | llama.cpp, some experts on GPU |
|---|---|---|---|---|
| Generate 128 tokens | 2.24 | 2.48 | 2.03 | **2.40 and 2.62** (two tests) |
| Generate 128 tokens after 4,096 | 2.31 | not tested | 1.85 | not tested |
| Read a 512-token prompt | **39.5** | **40.3** | 23.5 | 23.1 |

- **Prompt reading:** qwen4-ssd is about 1.7× faster than either llama.cpp setup.
- **Generation:** llama.cpp is 7–17% faster than qwen4-ssd's default when it keeps some experts on the GPU. With
  prefetch off, the two are about level.
- **Everyday use:** with prompts of about 40 tokens, qwen4-ssd read 3–6 tokens/s and wrote 1.8–2.0 tokens/s.

### Method

- **Hardware:** RTX 3050 Laptop (4 GB), Intel i5-13420H, WSL2 with 6 GB of RAM, mains power.
- **Memory:** every run had a 3,584 MiB RAM cap. Results may differ with more RAM, which could help either engine.
- **Input:** random tokens. With one real prompt, 63% of expert lookups were found in the caches, against 82% here.
- **Caches:** qwen4-ssd keeps its caches between runs. llama.cpp starts each test with the model dropped from the page
  cache.
- **llama.cpp:** a source snapshot dated 2026-11-24. Its `llama-bench` was rebuilt with one tokenizer setting changed so
  that it could load this file.
- **GPU memory:** qwen4-ssd's tensors peaked at 3,077 MiB, and the card was nearly full with PyTorch's overhead. llama.cpp
  used up to 2,397 MiB with experts on the CPU and 3,621 MiB with some on the GPU.

<details>
<summary>llama.cpp settings</summary>

Both setups used `-ngl 99 -fa 1 -ctk f16 -ctv f16 -lzm auto`, plus:

```text
Experts on CPU:       -ot "\.ffn_(gate|up|down)_exps\.weight=CPU"
Some experts on GPU:  -ot "blk\.([3-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight=CPU"
```

The second keeps the experts of the first three layers on the GPU. It was run by hand after the main benchmark. With no
offload settings, `llama-bench` runs out of GPU memory.

</details>

Raw results: [main run](docs/benchmarks/2026-12-08-rtx3050-laptop.json),
[earlier run](docs/benchmarks/2026-12-08-rtx3050-laptop-earlier-run.json) and
[llama.cpp with experts on the GPU](docs/benchmarks/2026-12-08-llama-cpp-gpu-experts.json).

### Cache policy and prefetch

Measured at v1. The LRU policy and its `--cache-policy` option have since been removed.

| Cache policy | Prefetch | Generate, tokens/s | Not in cache | Read from SSD per token |
|---|---|---|---|---|
| LFU (default) | On (default) | 2.24 | 18.4% | 183 MB |
| LFU | Off | 2.48 | 18.4% | 105 MB |
| LRU | On | 2.13 | 23.6% | 220 MB |
| LRU | Off | 2.09 | 23.6% | 134 MB |

Prefetch guesses which experts the next layer will need. With the default LFU policy it read about 70% more from the
SSD, and generation was 3–11% faster without it across two runs. LFU needs the SSD less often than LRU, but neither was
consistently faster.

### Reproducing

This needs `g++` and a CUDA build of llama.cpp, in `~/opt/llama.cpp` or the folder given by `--llama-cpp-dir`. It takes
about an hour and covers everything except the llama.cpp setup with experts on the GPU.

```bash
systemd-run --user --scope -q -p MemoryMax=3584M -p MemorySwapMax=0 \
  uv run python -m bench --ram-cache-mb 1024 --out-dir bench-out
```

## Accuracy

| Compared with | Result |
|---|---|
| llama.cpp (CUDA), same file and **same experts** | Cosine similarity of at least 0.996; the top token always matched except in near-ties |
| llama.cpp (CUDA), **each choosing its own experts** | Top token matched in 55 of 60 held-out positions (91.7%) |
| Its own uncached results, after 2,048 tokens | Same tokens, with logits within 0.0002 |
| Hugging Face `transformers`, on a tiny test model | Matches in FP32 |

The two engines choose a different set of experts in 12% of layer decisions, usually because the scores are very close.
Those differences add up over 40 layers. llama.cpp's own CPU and CUDA versions also matched each other in 55 of 60
positions.

For that reason, the llama.cpp check gives both engines the same experts, and separately limits how far their expert
scores may differ. This replaced an earlier check in which each engine chose its own experts, which qwen4-ssd did not
pass. [ADR-0006](docs/adr/0006-local-three-tier-parity-and-benchmark-rules.md) has the full criteria and reasoning.

## Limitations

- Generation is slow, at about 2 tokens/s.
- It supports one model file, and text only.
- It needs an NVIDIA GPU, on Linux or WSL2.
- It has been benchmarked on one machine.
- Its output can differ from llama.cpp's.

## Model file

qwen4-ssd downloads this file and verifies its checksum at every start, which takes under a minute.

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

The tests don't need the 32 GB model. The engine is about 6,700 lines of Python and Triton and 120 lines of C, not
counting blank lines, comments, docstrings, tests or the benchmark tool (`bench/`).
`uv run python -m bench.lines` prints the current count.

## License

The code is available under the [MIT License](LICENSE). The model is downloaded separately and has its own license.
