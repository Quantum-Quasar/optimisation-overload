# Ledger: Hierarchical Multi-Tier KV Eviction with Provable Bounds & O(1) Eviction
- **Directory:** `hierarchical-kv-eviction-heavyhitter/`
- **Audit Section(s):** `Sec 4.3 / Sec 5.2`
- **Verification Contract:** `python3 hierarchical-kv-eviction-heavyhitter/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Tiered-SHHR-Certified-KV` | `[PROMISING]` | `16.0x` KV compression (`8192 -> 512`); `97.13%` mass retained (`TVD=0.0287`), `100.0%` needle recall, `L2_err=0.0779 <= cert=0.6116` | Certified bound (exact TVD = $\delta$) | 3-tier sink + heavy-hitter + recency preserves both global sinks and distant needles |
| `O1-Bucket-HH-Evictor` | `[PROMISING]` | `41.44x` fewer metadata ops than linear-scan H2O (`47,092` vs `1,951,480`), within `0.0004` TVD of exact H2O | Approx (log-2 bucket quantization) | 32-bucket bitmask `ctz` achieves strict $O(1)$ worst-case/amortized insert+evict |
| `Naive-LinearScan-H2O` | `[NOT PROMISING]` | `41.44x` higher metadata ops (`1,951,480` vs `47,092`) at $M=512$ | Exact top-$M$ | $O(M)$ scan per token creates $O(L \cdot M)$ metadata bottleneck at large $M$ |
| `SinkOnly-NoHH-Streaming` | `[NOT PROMISING]` | `0.0%` distant needle recall, `TVD=0.4902`, `L2_err=2.7216` | No | Drops all mid-context heavy hitters once distance exceeds $M_{\text{rec}}$ |
| `SlidingWindow-NoSink-FIFO` | `[NOT PROMISING]` | `TVD=0.9970` (`0.30%` mass retained), `L2_err=2.7999`, `0.0%` needle recall | No | Evicting attention sinks `[0..3]` destroys softmax normalization |

## Reusable Verified Primitives (For Other Problems)
- **Exact TVD & Certified $L_2$ Output Error Bound (`evaluate_eviction_set` in `simulator.py`, Lean: `probability_mass_conservation`, `output_l2_bound_monotone`)**: $\operatorname{TVD}(p, \tilde{p}) = \delta$ and $\|o_{\text{exact}} - o_{\text{evict}}\|_2 \le 2\,\delta\,V_{\max}$.
- **$O(1)$ Bitmask-Bucketed Heavy-Hitter Evictor (`O1BucketHHEvictor`, Lean: `o1_amortized_beats_linear_scan_total`)**: Drop-in $O(1)$ quantized priority evictor using 32 log-spaced buckets and a single `ctz` bitmask instruction.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `SlidingWindow-NoSink-FIFO` — Pure sliding window keeping only the last $M$ tokens.
  - **`breaks_at`:** Immediately at $L = M + 1$ when position 0 (attention sink) is evicted (`TVD = 0.9970`, `99.7%` attention mass lost at $L=8192, M=512$).
  - **`salvage`:** Ring-buffer indexing logic is reusable for the $M_{\text{rec}}$ recency tier.
  - **`closeness`:** Viable only for models trained explicitly without attention sinks (e.g., strict sliding-window local attention layers).
- **`kind`:** `counterexample`
  - **`strategy`:** `SinkOnly-NoHH-Streaming` — StreamingLLM preserving sinks `[0..3]` + recency `[L-M_rec..L)`.
  - **`breaks_at`:** Any retrieval/needle token at distance $> M_{\text{rec}}$ from the query (`0.0%` needle recall and `TVD = 0.4902` when needles lie in `[132, 4096]` with $M_{\text{rec}} = 508$).
  - **`salvage`:** Sink pinning (`M_sink = 4`) is essential and directly incorporated as Tier 1 of `Tiered-SHHR-Certified-KV`.
  - **`closeness`:** Sufficient only for purely local language modeling perplexity without long-range retrieval.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Naive-LinearScan-H2O` — Scanning all $M_{\text{hh}}$ heavy-hitter scores every decode step to evict the exact minimum.
  - **`breaks_at`:** $M_{\text{hh}} \ge 252$ (`1,951,480` ops = `41.44x` overhead vs `O1-Bucket-HH-Evictor` for only `0.0004` TVD gain).
  - **`salvage`:** Exact score oracle serves as the ground-truth quality ceiling for testing approximate $O(1)$ evictors.
  - **`closeness`:** Acceptable only for tiny caches ($M_{\text{hh}} \le 16$) where linear scan fits in a single SIMD warp shuffle.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Per-head adaptive $M_{\text{hh}} / M_{\text{rec}}$ budget allocation (retrieval heads vs local heads) using water-filling DP.
- [ ] Compose `O1-Bucket-HH-Evictor` with paged KV block granularity (`B = 16` tokens/block) via block-max score aggregation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.3 / 5.2:** `[Empirical Note — Promising]` Three-tier sink + heavy-hitter + recency eviction backed by a 32-bucket bitmask $O(1)$ evictor (`hierarchical-kv-eviction-heavyhitter/`) retains `97.13%` attention mass (`TVD = 0.0287`, `100%` needle recall) at `16.0x` compression while cutting eviction metadata ops `41.44x` vs linear-scan H2O.
- **Section 4.3:** `[Empirical Note — Not Promising / Falsified]` Pure FIFO sliding window (`TVD = 0.9970`), sink-only streaming (`0%` needle recall, `TVD = 0.4902`), and $O(M)$ linear-scan H2O (`41.44x` ops overhead) are falsified.
