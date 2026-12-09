# Read unmodified GGUF directly via a tiny io_uring C shim with zero repacking

We stream **Routed experts** directly from the unmodified **Pinned GGUF** via a ~150-line zero-dependency C shim calling raw Linux `<linux/io_uring.h>` syscalls with `O_DIRECT` (falling back to threaded `pread` if `io_uring` is unavailable), instead of repacking experts into a contiguous custom disk file. Live NVMe `O_DIRECT` benchmarks on this machine proved reading 3 separate `576 KiB` `gate/up/down` slices matches a single contiguous `1,728 KiB` repacked read to `0.01 ms` (`1.75` vs. `1.76 ms` for 4 misses; `3.17` vs. `3.18 ms` for 8 misses), saving 32 GB of duplicate disk space and sharing one unmodified file with `llama.cpp`. Single-threaded `io_uring` beat 8-thread `pread` by `+9.4%` throughput on expert reads and `-39%` p99 latency on 4 KiB **PLE table** reads while avoiding any `liburing-dev` system package dependency.

## Considered Options

- **One-time expert-major disk repacker**: simplifies offset alignment, but wastes ~32 GB of disk space and breaks single-file sharing with `llama.cpp` for zero measured NVMe latency gain.
- **Pure-Python `os.pread` thread pool only**: zero C code, but measurably slower on WSL2 NVMe bursts and still requires aligned `O_DIRECT` buffers; kept as the automatic fallback path.
- **Link `liburing`**: slightly less syscall boilerplate, but requires installing `liburing-dev` outside Python/gcc.

## Amended (2026-12-09)

The threaded `pread` fallback is removed and `gcc` becomes a stated requirement: the reader reads **Routed experts** with io_uring straight into page-aligned **Expert slots** that copy the file's layout, so there is one read path, with no bounce buffer, no memcpy and no waves: the reader keeps a rolling queue of reads and callers wait on a group of them or check it without blocking. A missing `gcc` stops the engine with one error that names the package to install. (Each `Q4_0` expert matrix is exactly 144 pages, so a matrix's offset modulo 4096 is the same for every expert in a layer.) Revisit only if the Kaggle probe shows io_uring is blocked there and the Kaggle runs prove necessary.
