# qwen4-ssd

Runs the text model of **Qwen4-35B-A3B** on a 4 GB NVIDIA GPU and 6 GB of RAM, in Python and Triton. The
32 GB weight file stays on the SSD, and the experts each token needs are streamed from it as it runs.

v0.1 is an early release: it works, but it is slow and its output has not passed strict checks yet (see
[Known limits](#known-limits)).

## Requirements

- Linux or WSL2 on x86-64
- NVIDIA GPU with 4 GB of VRAM and a current driver
- 6 GB of RAM
- An NVMe SSD with about 40 GB free: 32 GB for the model, about 7 GB for the Python environment. The model
  must be on a filesystem that supports `O_DIRECT`, such as ext4. Under WSL2, not `/mnt/c`.
- [uv](https://docs.astral.sh/uv/), which also provides Python 3.12
- `gcc`, for the faster `io_uring` disk reader. Without it, plain `pread` is used.

## Install

```bash
git clone -b release/v0.1 https://github.com/kiranscript/Qwen4-35B-in-python.git
cd Qwen4-35B-in-python
uv sync
```

## Quick start

The first run downloads the model (`Qwen4-35B-A3B-Q4_0.gguf` from `bartowski/Qwen4-35B-A3B-GGUF`, 32 GB)
into the Hugging Face cache. Every run then takes about a minute to start, because it loads the model and
checksums the whole file.

The two options `--ram-cache-mb 256 --max-context 2048` keep memory use low. Keep them on a 6 GB machine.

One prompt:

```bash
uv run qwen4-ssd generate -p "What is the capital of Australia?" --no-thinking --stats --max-tokens 128 --ram-cache-mb 256 --max-context 2048
```

Chat:

```bash
uv run qwen4-ssd generate --no-thinking --stats --ram-cache-mb 256 --max-context 2048
```

Type a message and press Enter. `/reset` clears the conversation and `/exit` quits. The conversation can hold
2,048 tokens in total; when it is full, use `/reset`.

Leave out `--no-thinking` to let the model reason before it answers, which takes many more tokens. Replies
stop at `--max-tokens` (default 256). `uv run qwen4-ssd generate --help` lists the other options.

## Speed and memory

Measured on an RTX 3050 Laptop GPU (4 GB) with 6 GB of WSL2 RAM, with the quick-start memory options.

| | |
|---|---|
| Writing a reply | 1.5-2.0 tokens/s |
| Reading a short prompt | 5-8 tokens/s (5.0-6.4 on this release) |
| Peak VRAM | 2.9 GB |
| Peak RAM | 2.4 GB |
| Startup | about 1 minute |

Your speed depends heavily on your SSD. `uv run qwen4-ssd bench-ssd` measures it without needing the model.
Its predicted tokens/s are optimistic: on this machine it predicts 3.5-8, well above the measured speed.

In a 60-token comparison with llama.cpp's GPU build on the same weight file, this engine picked the same next
token 57 times (95%). That is a small agreement test, not a quality score. It was run on the development
branch that is adding the strict checks, not on this release.

## Known limits

- The strict parity checks against llama.cpp and between this engine's own code paths do not pass yet
  ([#9](https://github.com/kiranscript/Qwen4-35B-in-python/issues/9)).
- 16-bit rounding means output can differ between runs or cache states, even with the default greedy decoding.
- `qwen4-ssd benchmark` is not included in v0.1. It is listed in `--help` but only reports that it is not
  implemented.
- Linux and WSL2 with an NVIDIA GPU only.
- Text only. The model's vision encoder and its speculative-decoding head are not supported.
