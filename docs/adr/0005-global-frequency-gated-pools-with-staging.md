# Use global frequency-gated expert pools with staging bypass

Both the **VRAM bank** (~1.55 GiB default) and the pinned **RAM tier** (~1.5 GiB default) are managed as global pools across all 40 layers with whole-expert `(layer, expert_id)` **Expert slots**, using frequency-gated admission with aging (LFU-with-decay) plus dedicated GPU **Staging buffers** (with a `--cache-policy lru` toggle for ablation). Cold one-off misses execute directly out of a **Staging buffer** without evicting a genuinely hot expert from the ~900-slot **VRAM bank**, preventing long-tail routing noise from thrashing the cache.

## Considered Options

- **Plain global LRU only**: slightly simpler (~40 fewer lines), but every cold miss evicts an active **Expert slot**, degrading hit rates when a single token routes through rare experts.
- **Fixed per-layer static budgets**: avoids global bookkeeping, but wastes slots on uniform-routing layers while starving skewed layers whose top experts dominate reuse.
- **Per-matrix (`gate`/`up`/`down`) slot granularity**: adds triple the metadata and partial-hit complexity for zero benefit because all three matrices of a **Routed expert** always activate together.

## Measured at v1 (2026-12-08)

The automatic sizes are smaller than estimated above. The **VRAM bank** holds 443 **Expert slots** at an 8,192-token
context. The automatic **RAM tier** is capped at a quarter of the smallest of host RAM, 6 GiB and the cgroup limit, so
it stays inside the **Memory envelope** on larger hosts.

## Amended (2026-12-09)

During decoding, cold misses run from a few **Spare slots** in the **VRAM bank** instead of a **Staging buffer**; **Staging buffers** remain only for **Conveyor prefill**. The `--cache-policy lru` toggle is removed: in simulation on real traces, LFU-with-decay beat LRU at every cache size, and a decay half-life of about 8 tokens beat 24.

How the simpler cache works (#23):

- The **VRAM bank** and the **RAM tier** hold different experts, never the same one. A missed expert is admitted to the bank only if its score is higher than the weakest resident's, and an expert evicted from the bank moves down to the RAM tier only if it beats that tier's weakest.
- Scores are LFU with decay by token: each use adds an increment that doubles every half-life, so no ageing pass is needed. The half-life is `DEFAULT_DECAY_HALF_LIFE_TOKENS` (8), set per engine with `decay_half_life`.
- Decoding copies each missed expert into one of `spare_slots` extra bank slots (default `DEFAULT_SPARE_SLOTS_PER_ROUTE` = 2 per routed expert of a token, 16 on the **Target checkpoint**) and runs it from there. An admitted expert keeps that slot, and the evicted resident's slot becomes a Spare slot, so admission copies nothing. The Spare slots come out of the VRAM budget when the bank is sized automatically; with an explicit `vram_cache_mb` they are added on top.
- SSD reads land directly in RAM-tier slots, so the tier never has fewer slots than one route needs, whatever `ram_cache_mb` says. A RAM slot is held while a read or a GPU copy targets it, and generation counters make a newer hold outlive an older one (the prototype's NaN bug was a slot reused too early).

## Amended (2026-12-09): Lookahead prefetch (#24)

Lookahead prefetch reads the top `prefetch_k` (default `DEFAULT_PREFETCH_K` = 6, chosen by the #25 sweep, never more than a token's routes) of the experts that layer `L + 1`'s router predicts from layer `L`'s output, which the decode graph copies to the host.

- Layer `L`'s own SSD reads are submitted first, then the missing guesses, so a guess never queues ahead of a demand read and cannot evict a RAM entry layer `L` is about to hit (those are held from the moment the layer chooses them).
- Each guess is its own read group. A layer waits only for the guesses it uses; a wrong guess finishes in the background and stays as an ordinary RAM entry with a zero score, the first to be evicted.
- Guesses only take RAM slots beyond the one route's worth that demand reads need, and beyond guesses still in flight.

## Amended by #25 (2026-12-09)

With a cgroup memory limit of 6 GiB or less, the automatic **RAM tier** fills the limit minus `DEFAULT_RAM_RESERVE_BYTES` (2.05 GiB, which covers the 1.7 GiB the process uses before any cache plus growth) and the landing slots, about 2.2 GiB under the Headline benchmark's 4.25 GiB cap. The quarter-of-memory cap now applies only when no such limit exists.
