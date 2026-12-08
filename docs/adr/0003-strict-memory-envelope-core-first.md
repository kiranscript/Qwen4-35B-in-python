# Enforce a strict 4 GiB VRAM + 6 GiB RAM envelope and ship core streaming before MTP

v1 targets Linux/WSL2 under a hard, verified **Memory envelope** (`≤ 4 GiB` VRAM, `≤ 6 GiB` RAM) and ships the core 3-tier streaming engine (**VRAM bank**, **RAM tier**, `io_uring` NVMe reads, **Lookahead prefetch**, and **Conveyor prefill**) in ~1,500–2,200 core lines of readable Python and Triton. We explicitly defer the bundled `blk.40` **MTP head** to Milestone 2, defer hybrid CPU execution of RAM-resident misses unless profiling proves PCIe H2D is a real bottleneck, and exclude native Windows `FILE_FLAG_NO_BUFFERING` from v1.

## Considered Options

- **Include `blk.40` MTP speculative decoding in v1**: could lift `Q4_0` decode toward 20+ tok/s at launch, but adds ~250–350 LoC of multi-token verification/rollback state and delays shipping within the initial `Qwen4-35B-A3B` release window.
- **Allow 16–32 GiB host RAM caching**: easier to hit higher `tok/s`, but sacrifices the verifiable RAM-starved NVMe streaming constraint that differentiates this project from RAM-heavy 4 GB VRAM setups.
- **Hybrid CPU AVX2 execution for RAM misses**: avoids PCIe copies for warm misses like `magnitude`, but requires maintaining a parallel C/OpenMP quantized matvec path before profiling proves it matters.

## Measured at v1 (2026-12-08)

The size target was not met: the core is about 6,700 lines of Python and Triton (without blank lines, comments or
docstrings) plus 119 lines of C. The envelope and the scope decisions above stand.
