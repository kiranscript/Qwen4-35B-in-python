# Kaggle probe (issue #17, spec #11)

Decides where #28's reference runs go: one probe run on a Kaggle T4 x2 session reports the disk and filesystem,
`O_DIRECT` and io_uring inside the container, whether `nvcc` can build CUDA `llama.cpp`, and whether Triton kernels
run on compute capability 7.5. Colab is not used.

## Human steps (once)

```bash
kaggle/wizard.sh
```

Walks through the phone-verified Kaggle account, the CLI login (OAuth, or an API token), and uploading the
**Pinned GGUF** as a private dataset (`/kaggle/working` holds only 20 GB). It saves your username in the git-ignored
`kaggle/.env`.

## Run the probe

```bash
python kaggle/kernel.py push        # renders kaggle/.build/probe and runs `kaggle kernels push` on a T4 x2 session
python kaggle/kernel.py status      # until COMPLETE
python kaggle/kernel.py output      # downloads to kaggle/.output/probe and prints the summary
python kaggle/kernel.py logs        # the live/finished log
```

`push --dry-run` only renders the folder and prints the command. `push --no-build-llama` skips the ~35 minute CUDA
`llama.cpp` build. The probe is `kaggle/probe/probe.py`; `kernel.py` inlines `qwen4_ssd/_io_uring.c` into it so the
probe tests the real shim. It also runs locally (`PROBE_BUILD_LLAMA=0 python kaggle/probe/probe.py`; it uses CUDA for the
Triton section, so take the GPU lock).

Post the findings and the go/no-go on #17.

## Reference logits for #28

`llama.cpp` writes the reference logits on Kaggle; our engine is scored against them locally (Kaggle blocks io_uring,
so the engine's reader can't run there).

```bash
uv run python kaggle/reference.py tokens.txt      # one chunk of token ids per line (bench.ppl_kl.wikitext_chunks)
kaggle kernels status <owner>/qwen4-ssd-reference-logits
kaggle kernels output <owner>/qwen4-ssd-reference-logits -p out --file-pattern '^(cuda|cpu)\.f32$'
```

One run takes about 90 minutes of GPU quota (build 35, download 7, CUDA pass 14, CPU pass 33). The two files are
8.1 GB each. The kernel downloads the Pinned GGUF from Hugging Face, so it doesn't need the private dataset.
Put the files in a reference directory with `bench.ppl_kl.ensure_reference`, then run
`uv run python -m bench.ppl_kl compare`.
