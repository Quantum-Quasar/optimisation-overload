# Graveyard: Rejected & Failed Long-Stream KV-Cache Designs

All failure modes below are formally proved in `proofs.lean` and deterministically verified by `sim.py` and `verify.py` (`T = 4096, L_train = 256, S_sink = 4, W = 124`).

---

## 1. `Naive-Sliding-Window` (Evicting Initial Tokens `[0..3]` at `t = 128`)
- **Design:** Keep a pure sliding window of the most recent `128` tokens (`[t-127 .. t]`), dropping initial tokens `[0..3]` as soon as `t >= 128`.
- **Failure Mode:** Formally proved in `sink_eviction_mass_distortion` (`proofs.lean`): initial tokens act as low-frequency attention sinks absorbing `~85.8%` of surplus softmax probability mass. Evicting them forces `100%` of that surplus mass onto unrelated background window tokens with non-zero value vectors, triggering immediate attention-output collapse (perplexity explosion in real LLMs).
- **Quantitative Breakdown (`sim.py`):**
  - `SinkMass` drops to **`0.0%`** (vs `85.8%` oracle / `97.5%` StreamingLLM).
  - Post-eviction mean L2 error explodes to **`6.1519`** (**`16.8×` worse** than `StreamingLLM-RingBuf`'s **`0.3667`**).

## 2. `Naive-Absolute-RoPE` (Retaining Sinks Without Cache-Relative RoPE Shifting)
- **Design:** Keep the `4` attention sinks + `124` recent tokens, but assign raw absolute stream positions `pos = t` (up to `4095`) instead of contiguous cache-relative positions `[0 .. 127]`.
- **Failure Mode:** Formally proved in `absolute_rope_ood_violation` (`proofs.lean`): once `t >= L_train = 256`, RoPE angles extrapolate out of distribution (`240` OOD eval steps, `max_pos = 4080`), scrambling Q-K phase alignment and destroying sink attraction.
- **Quantitative Breakdown (`sim.py`):**
  - `SinkMass` collapses from `85.8%` to **`13.0%`**.
  - Post-eviction mean L2 error explodes to **`5.2287`** (**`14.3×` worse** than `StreamingLLM-RingBuf`'s **`0.3667`**).

## 3. `Array-Shift-Eviction` (`O(W)` Memcpy Per Token Instead of `O(1)` Circular Ring Pointer)
- **Design:** Evict the oldest window token by shifting `K_buf[S+1 : S+W]` left by 1 (`K_buf[S : S+W-1] = K_buf[S+1 : S+W]`) on every decode step.
- **Failure Mode:** Formally proved in `ring_eviction_o1_dominates_shift` (`proofs.lean`): incurs `O(W)` HBM read-modify-write copies per token instead of `O(1)` circular pointer overwrite.
- **Quantitative Breakdown (`sim.py`):** Over `T = 4096` tokens (`3,968` evictions), `O(W)` array shifting performs **`507,904` KV-slot copies** vs **`3,968` `O(1)` ring overwrites** (**`128×` excess memory traffic**).
