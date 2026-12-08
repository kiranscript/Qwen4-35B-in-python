# qwen4-ssd

Runs the text model of **Qwen4-35B-A3B** on a 4 GB NVIDIA GPU and 6 GB of RAM, in Python and Triton. The
32 GB weight file stays on the SSD, unmodified, and the experts each token needs are streamed from it as it
runs.

It is not fast: about **2.2 tokens/s** when writing a reply on an RTX 3050 Laptop. That is level with a tuned
llama.cpp on the same file and machine. Reading a 512-token prompt it is **1.7× faster** (39 against 24
tokens/s).

```text
$ uv run qwen4-ssd generate -p "Explain in three sentences why the sky is blue." --no-thinking --stats --max-tokens 100
Sunlight entering Earth's atmosphere collides with gas molecules, which scatter shorter (blue) wavelengths
of light far more strongly than longer ones — a phenomenon called Rayleigh scattering. [...]
[stats] prefill=5.59 tok/s (34 tok) | decode=1.98 tok/s (99 tok) | hits: VRAM 47.3% (16415) RAM 16.1% (5580)
NVMe 36.6% (12724) | prefetch=56.8% (6165/10845) | peak_vram=2943.8 MiB | peak_rss=2929.2 MiB |
nvme=1.04 GB/s (29563.27 MiB)
```

## Requirements

- Linux or WSL2 on x86-64
- NVIDIA GPU with 4 GB of VRAM and a current driver
- 6 GB of RAM
- An NVMe SSD with about 40 GB free (32 GB model, about 7 GB Python environment). The model must be on a
  filesystem that supports `O_DIRECT`, such as ext4. Under WSL2, not `/mnt/c`.
- [uv](https://docs.astral.sh/uv/), which also provides Python 3.12
- `gcc` for the `io_uring` disk reader (without it, plain `pread` is used)
- Mains power. In a full benchmark run on battery, the reference laptop managed about half the speed.

## Install

```bash
git clone https://github.com/kiranscript/Qwen4-35B-in-python.git && cd Qwen4-35B-in-python && uv sync
```

Check your SSD before downloading 32 GB:

```bash
uv run qwen4-ssd bench-ssd
```

It reads a 256 MiB temporary file the way the engine reads experts, then predicts speed. The SSD part is
measured on your machine; the compute part is fixed at what an RTX 3050 Laptop needs, so a different GPU will
differ.

## Run

The first run downloads the model into the Hugging Face cache. Every start loads the model and checksums the
whole file, which takes under a minute.

```bash
# One prompt
uv run qwen4-ssd generate -p "What is the capital of Australia?" --no-thinking --stats

# Chat: /reset clears the conversation, /exit quits
uv run qwen4-ssd generate --no-thinking --stats
```

Without `--no-thinking` the model reasons before it answers, which takes many more tokens. Replies stop at
`--max-tokens` (default 256). The context holds `--max-context` tokens (default 8192). The caches size
themselves; `--vram-cache-mb` and `--ram-cache-mb` override that.

## Why it fits

The weight file is 32.17 GB, far more than 4 GB + 6 GB:

| Part | Size | Where it lives |
|---|---|---|
| Routed experts (40 layers × 256) | 18.66 GB | SSD, with the busiest in the VRAM bank and RAM tier |
| Per-layer n-gram embedding (PLE) table | 11.52 GB | SSD, 16 small rows read per token |
| Everything else (backbone) | 1.94 GB | GPU, except the token embedding in RAM |
| Speculative-decoding head (unused) | 0.03 GB | SSD |

Each token uses 8 of 256 experts in each of 40 layers: 320 experts of about 1.77 MB, or **568 MB per token**
if nothing is cached. At 2 GB/s that alone is 0.28 s, so caching decides the speed.

GPU memory at `--max-context 8192`, measured:

| | MiB |
|---|---|
| Backbone | 1,620 |
| KV cache (10 sparse-attention layers, FP32) | 330 |
| Recurrent state (30 DeltaNet layers) | 63 |
| Staging for one-off experts (16 slots) | 28 |
| VRAM bank: 443 expert slots of 1.75 MiB | 775 |
| Kept free for CUDA and temporaries | about 350 |

A shorter context leaves room for a bigger VRAM bank (530 slots at 4,608).

In host RAM, the RAM tier takes at most a quarter of the smallest of: your RAM, 6 GiB, and any cgroup
limit; less if little memory is free. On the reference machine that was 634 slots (1.1 GiB), and the process
peaked at about 2.9 GiB resident.

## How it works

```text
Pinned GGUF on NVMe ──O_DIRECT, io_uring──▶ pinned host buffers ──▶ RAM tier
                                                    │                    │
                                                    ▼                    ▼
                                    Staging buffer (one-off experts)  VRAM bank
                                                    └──────▶ Triton kernels ◀──┘
```

- **No repacking.** Experts are read straight from the unmodified Pinned GGUF by a 119-line C `io_uring` shim, with a `pread`
  fallback.
- **VRAM bank and RAM tier**, shared by all layers, keep the most frequently used experts, with aging. An
  expert needed once runs from the staging buffer without evicting a hot one.
- **Lookahead prefetch** guesses the next layer's experts and starts reading them early
  (see [what it is worth](#cache-policy-and-prefetch)).
- **Conveyor prefill** reads each needed expert once per prompt chunk and shares it between all tokens of the
  chunk, which is why prompts are much faster per token than replies.
- **Quantized Triton kernels** work on the file's own formats (Q4_0, Q4_1, Q8_0, Q6_K; the few Q5_0 tensors
  are converted losslessly to Q8_0 at load).
- Activations and KV cache are FP32, and expert outputs are summed in float64, so results do not depend on
  what happened to be cached.

Terms are defined in [GLOSSARY.md](GLOSSARY.md); design decisions are in [docs/adr/](docs/adr/).

## Is the output right?

`qwen4-ssd benchmark` reports no speed unless the llama.cpp check and the self-check below pass in the same
run. The `transformers` check runs in the test suite.

**Against Hugging Face `transformers`** (in the test suite): a tiny random model with the same structure
matches in FP32.

**Against llama.cpp** (CUDA build, same Pinned GGUF): 120 next-token positions, each computed three ways (360
evaluations). Logits have a cosine similarity of at least 0.9962 (mean 0.9996), and the top token agrees in
every case that is not a near-tie.

This comparison **makes our engine use the experts llama.cpp chose**. Our own router picked a different set
in 12.2% of layer decisions, and the check requires every such difference to be a near-tie (probability gap
at most 0.0019 observed, limit 0.0025). Small rounding differences flip those ties and then compound over 40
layers. Left to choose its own experts, the engine agreed with llama.cpp's top token on 91.7% of the harder
held-out set (minimum cosine 0.935); llama.cpp on CPU against llama.cpp on GPU scored the same (91.7%,
0.933).

**Against itself:** with both caches and prefetch on, at depth 2,048, the engine produces the same greedy
tokens as the uncached path, with logits within 0.0002.

The exact criteria, and why they are what they are, are in
[ADR-0006](docs/adr/0006-local-three-tier-parity-and-benchmark-rules.md).

## Benchmarks

Reference machine: RTX 3050 Laptop (4 GB), Intel i5-13420H, WSL2 with 6 GB of RAM, mains power. All engines
ran inside the same cgroup with a **3,584 MiB host-memory cap** (below the 6 GiB budget). Tokens/s, median of
3 runs:

| | qwen4-ssd | llama.cpp, tuned | llama.cpp, default |
|---|---|---|---|
| Generate 128 tokens, depth 0, warm | 2.24 | 2.03 | out of GPU memory |
| Generate 128 tokens, depth 4,096, warm | 2.31 | 1.85 | out of GPU memory |
| Generate 128 tokens, depth 0, cold (1 run) | 2.18 | not measured | out of GPU memory |
| Generate 128 tokens, depth 4,096, cold (1 run) | 2.50 | not measured | out of GPU memory |
| Read a 512-token prompt | 39.5 | 23.5 | out of GPU memory |
| Peak GPU memory, MiB | 3,077 (tensors) | 2,397 (whole GPU) | |
| Peak resident RAM, MiB | 3,103 | 3,145 | |

How to read it:

- **Reply speed is a tie.** An earlier full run the same day measured 2.38 against 2.48 at depth 0, with
  llama.cpp ahead. Its prompt reading was 42.2 against 25.0.
- "Cold" starts with empty expert caches. They fill within a few tokens, so cold and warm differ by less than
  the run-to-run noise.
- **Default** is `llama-bench` with no offload flags, which tries to put the whole model on the GPU.
  **Tuned** adds `-ngl 99 -ot "\.ffn_(gate|up|down)_exps\.weight=CPU" -fa 1 -ctk f16 -ctv f16 -lzm auto`.
- The two GPU figures are measured differently. Ours counts tensors only; with PyTorch's allocator cache and
  the CUDA context, the card is nearly full during long prompts.
- Prompts are random token IDs, which reuse experts less than real text would.
- "Warm" keeps our expert caches between runs. For llama.cpp the weight file is dropped from the page cache
  before each cell, so its first of 3 runs starts cold.
- The stock `llama-bench` cannot load this GGUF (unknown pre-tokenizer name), so the harness builds a copy
  with that one setting overridden. The llama.cpp tree was a source snapshot dated 2026-11-24 with no commit
  recorded.
- [`magnitude`](https://github.com/magnitudedev/magnitude) was not installed and was not compared.
- Chat feels slower than the table. In separate `generate --stats` runs with real prompts of about 40 tokens,
  we measured 3–6 tokens/s reading them and 1.8–2.0 tokens/s replying.

The full report is in
[docs/benchmarks/2026-12-08-rtx3050-laptop.json](docs/benchmarks/2026-12-08-rtx3050-laptop.json), and the
[earlier run](docs/benchmarks/2026-12-08-rtx3050-laptop-earlier-run.json) is next to it.

### Cache policy and prefetch

| Policy | Prefetch | Generate, depth 0 (3 runs) | Read 512 tokens | Experts missing both caches | Read from SSD per token |
|---|---|---|---|---|---|
| LFU (default) | on (default) | 2.24 (2.16–2.27) | 39.5 | 18.4% | 183 MB |
| LFU | off | 2.48 (2.47–2.52) | 40.3 | 18.4% | 105 MB |
| LRU | on | 2.13 (2.13–2.40) | 39.8 | 23.6% | 220 MB |
| LRU | off | 2.09 (1.93–2.76) | 38.3 | 23.6% | 134 MB |

LFU misses less often than LRU, but the speed gain is small and was not stable between the two runs.
**Prefetch did not help**: it read about 70% more from the SSD and was no faster (about 10% slower with LFU in
this run). `--no-prefetch` is a reasonable choice.

### Reproduce

You need a CUDA build of llama.cpp (default `~/opt/llama.cpp`, or `--llama-cpp-dir`) and `g++`. A full run
takes about an hour.

```bash
systemd-run --user --scope -q -p MemoryMax=3584M -p MemorySwapMax=0 \
  uv run qwen4-ssd benchmark --ram-cache-mb 1024 --out-dir bench-out
```

## Model

The engine downloads and verifies exactly this file:

- Repository: [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)
- File: `Qwen4-35B-A3B-Q4_0.gguf` (32,171,284,768 bytes)
- Revision: `beca70cfdea28322e3ed11e224848936fb0ccfc6`
- SHA-256: `5e11353aa0d491b399c67f6a27faec40574f33d85c8c6359a3fe1951c541f196`

## Code size

About **6,700 lines of Python and Triton plus 120 lines of C**, not counting blank lines, comments,
docstrings, tests or the benchmark harness (another 3,800 lines). That is about three times the 1,500–2,200
lines the design aimed for; much of it is the GGUF loader, validation and the CLI.

## Known limits

- Slow. Replies run at about 2 tokens/s.
- Measured on one machine.
- Linux and WSL2 with an NVIDIA GPU only.
- Text only. The vision encoder and speculative decoding are not supported.
- The next token can differ from llama.cpp's when expert routing is close to a tie.

## Development

```bash
uv run pytest
uv run ruff check qwen4_ssd tests
uv run mypy qwen4_ssd
```

Tests that compare against `transformers` run on the tiny model and do not need the 32 GB download.

## License

[MIT](LICENSE) for the code. The model weights are downloaded separately and have their own license.
