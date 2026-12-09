# Define the headline claim's workload, memory cap, parity evidence and line count

The public claim ("~XX tok/s inside 4 GB VRAM + 6 GB RAM, ~2,000 lines, parity-verified against llama.cpp") is measured one fixed way, so readers can reproduce it and critics can't reinterpret it.

- **Speed** is the **Headline benchmark**: average decode speed over a committed set of eight real chat prompts (coding, story, science explanation, maths, non-English, multi-turn dialogue, summarising a pasted paragraph, a reasoning puzzle), fixed before the final measurement, 128 tokens each with greedy decoding, starting from an empty expert cache, at a 4,608-token maximum context, on mains power. Random-token `tg128` (cold and warm, depth 0 and 4096) and `pp512` from ADR-0006 stay in the full report. Real text and random tokens differ a lot: on 2026-12-08 the shipped engine ran 2.2 tok/s on random tokens but 1.2–1.6 tok/s on real prompts.
- **Memory**: the machine is a 6 GiB Linux VM. The engine runs in a cgroup capped at 4.25 GiB with swap disabled, so overrunning kills the engine instead of swapping. WSL's own swap file therefore can't help the engine. Each headline run publishes the cap and the measured peak. 4.25 GiB leaves about 150 MiB for the rest of the VM. We chose it over 3.5 GiB because the extra RAM tier capacity cuts SSD reads by about 20% in simulation.
- **Parity evidence** keeps all three ADR-0006 gates and adds a free-running comparison with `llama.cpp` on the same **Pinned GGUF**: perplexity, KL divergence and top-1 agreement over the first 8,192 tokens of the wikitext-2-raw test set (two 4,096-token chunks), with `llama.cpp` CPU vs CUDA as the control. It passes when our mean KL from `llama.cpp` CUDA is no larger than `llama.cpp` CPU's mean KL from `llama.cpp` CUDA. Until it passes, we publish the numbers but don't use the word "parity". The free-running comparison is what we publish, because Tier 2 replays `llama.cpp`'s expert choices and reads as "forced to match".
- **Size**: lines are counted by a committed script, as code lines (excluding blanks, comments and docstrings) in the `qwen4_ssd` package, with the benchmark harness and tests outside it. C is counted separately. 2,000 Python + Triton lines and 150 C lines are targets for a tiny engine, not hard caps; the README reports the real count.

## Amended (#29, 2026-12-09)

The **Baseline** keeps all **Routed experts** on the CPU (`-ngl 99 -fa 1 -ctk f16 -ctv f16 -lzm auto -ot "\.ffn_(gate|up|down)_exps\.weight=CPU"`), because bare defaults run out of GPU memory on the 4 GiB card (`cudaMalloc` fails allocating 18,947 MiB).

## Considered Options

- **Keep random-token `tg128` as the headline**: matches `llama-bench`, but overstates real use for this engine (random tokens spread routing in a way that suits the cache differently from real text).
- **3.5 GiB engine cap**: more headroom for the rest of the VM, but about 10–15% slower.
- **Fail CI above 2,000 lines**: makes the claim unbreakable, but pushes code into hard-to-read density, against the goal of a small readable engine.
