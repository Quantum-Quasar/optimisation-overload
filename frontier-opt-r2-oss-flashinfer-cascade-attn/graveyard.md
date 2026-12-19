# Graveyard: Rejected Naive Cascade & Prefix-Attention Designs

Each entry documents a naive prefix-sharing or attention-merging design that fails quantitatively or numerically, grounded in `flashinfer-ai/flashinfer` (`flashinfer/cascade.py`, `include/flashinfer/attention/cascade.cuh`) and `sim.py`.

---

## 1. `[NOT PROMISING]` Unconditional Cascade Attention at `B = 1` or Short Shared Prefixes
- **Idea:** Always route decode requests through 2-level or 3-level Cascade Attention regardless of batch size `B` or shared prefix length `L_shared`.
- **Breaks At:** `B = 1` (or `L_shared < 1024` at small `B`), where shared KV reads save zero or negligible HBM bytes while paying `12.0 us` per extra merge kernel launch.
- **Quantitative Failure Mode:**
  - At `B = 1` (`L_shared = 8192, L_unique = 256`), 2-level Cascade is **2.0× slower** (`24.2 us` vs `12.2 us`, `0.50×` speedup) and 3-level Cascade is **3.0× slower** (`36.2 us` vs `12.2 us`, `0.34×` speedup).
  - Formally proven in `cascade_zero_savings_at_unit_batch_or_no_prefix`: `L_shared + B·L_unique = B·(L_shared + L_unique)` when `B = 1`.

## 2. `[NOT PROMISING]` Over-Partitioning into Deep Cascade Levels with Zero Group Sharing (`G = B`)
- **Idea:** Split every distinct document or turn boundary into its own cascade level even when `G = B` (each request belongs to a unique group).
- **Breaks At:** `B = 4, G = 4` (1 query per document group), where the middle level reads `4 × L_doc` tokens — identical to no sharing — while adding an extra `12.0 us` LSE merge kernel.
- **Quantitative Failure Mode:**
  - At `B = 4, G = 4`, 3-level Cascade regresses to **`54.9 us` (`0.88×` slower than standard `48.6 us`)**, whereas 2-level Cascade achieves `25.3 us` (`1.92×` speedup). Matches the explicit warning in `flashinfer/cascade.py` (`MultiLevelCascadeAttentionWrapper`): *"it's not always beneficial to increase the number of levels because of the overhead of merging attention results."*

## 3. `[NOT PROMISING]` Naive Unshifted `exp(LSE)` Merging Without `s_max` Subtraction or Empty-State Guard
- **Idea:** Merge two attention states directly via `w_a = exp(s_a)`, `w_b = exp(s_b)`, `O = (w_a O_a + w_b O_b) / (w_a + w_b)` without max-shifting (`s_max = max(s_a, s_b)`) or guarding `-inf` empty segments.
- **Breaks At:** Logit magnitudes `|s| > 88.7` in FP32 (`exp(89) = inf -> inf/inf = NaN`) or empty segments (`L = 0`, where `(-inf) - (-inf) = NaN` and `0 / 0 = NaN`).
- **Quantitative Failure Mode:**
  - Produces `100% NaN` outputs on extreme-logit heads (`s in [500, 800]`) and empty-prefix/empty-suffix segments. FlashInfer's `MergeStateKernel` (`cascade.cuh` lines 55–62) fixes both via `s_max` subtraction + `ptx_exp2(max(s - s_max, -inf))` + `(d_sum > 0.f) ? ... : 0.f`.

## 4. `[NOT PROMISING]` Standard Per-Query Paged Attention Without Prefix Sharing
- **Idea:** Re-read the shared system prompt (`L_shared = 8192`) independently for every request in a batch of `B = 128` queries.
- **Breaks At:** High-concurrency shared-prefix serving (`B >= 8`), where HBM bandwidth saturates reading identical KV pages `B` times.
- **Quantitative Failure Mode:**
  - At `B = 128`, standard attention reads **`1,081,344` KV tokens/layer (`4.43 GB/layer`)**, taking **`1,555.5 us/layer`**, whereas 2-level Cascade reads **`40,960` KV tokens/layer** (`26.40×` HBM reduction) in **`70.9 us/layer` (`21.93×` speedup)**.
