# Graveyard: Failed & Rejected Designs (`audio-rvq-streaming-latency-jitter`)

All failure modes below are quantitatively reproduced by `sim.py` and `verify.py` across `f ∈ {12.5, 25.0, 50.0} Hz` and `Q ∈ {8, 16, 32}` RVQ levels (`T = 120` frames, `gpu_step_ms = 4.2 ms`, ITU-T G.114 `< 150 ms` interactive ceiling, `ViSQOL >= 3.80` quality floor, `< 1.0%` underrun floor).

---

### 1. Flat Autoregressive Multi-Codebook Decoding (`flat_ar`, `Q * T` Steps)
- **`kind`:** `hardware_wall`
- **`strategy`:** Flatten all `Q` RVQ codebooks per frame into a single autoregressive sequence (`Q * T` sequential Transformer steps).
- **`breaks_at`:** Violates real-time factor (`RTF = Q * t_step / frame_ms > 1.0`) as soon as `Q * 4.2 ms > frame_ms`: fails at ALL `50 Hz` configs (`RTF = 1.68` at `Q=8`, `3.36` at `Q=16`, `6.72` at `Q=32`, triggering `97.5%–99.2%` playout underruns!), fails at `25 Hz` for `Q >= 16` (`RTF = 1.68–3.36`), and violates `< 150 ms` TTFA at all `12.5 Hz` configs (`163.6–270.4 ms`). Only `1/9` cells pass.
- **`salvage`:** Serves as the full-causality acoustic fidelity upper bound (`ViSQOL = 4.088–4.380`).
- **`closeness`:** Viable only for offline synthesis or tiny `Q <= 4` at low frame rates; streaming interactive audio requires parallelized delay-pattern decoding.

### 2. Parallel Independent Codebooks (`parallel_independent`, Zero Delay)
- **`kind`:** `counterexample`
- **`strategy`:** Emit all `Q` RVQ codebooks simultaneously at every step (`d_q = 0`, `T` total steps) with zero cross-codebook causal conditioning.
- **`breaks_at`:** Fails the `ViSQOL >= 3.80` conversational quality floor on **`9/9` cells**: drops to `3.188` at `Q = 8`, `3.084` at `Q = 16`, and **`2.980`** at `Q = 32` (`-1.40` MOS below Flat AR) because fine acoustic residual codebooks cannot condition on the coarse semantic token emitted in the same frame.
- **`salvage`:** Achieves minimal compute steps (`T`) and `< 150 ms` TTFA (`72.2–140.2 ms`).
- **`closeness`:** Revives immediately by adding just a `1`-step causal semantic delay (`d_0 = 0 < d_1 <= ... <= d_{Q-1}`), which restores `ViSQOL >= 3.968–4.258` while keeping `TTFA < 105 ms`.

### 3. Coarse-First Unpipelined Chunk Refinement (`coarse_first_unpipelined`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Generate a full chunk of `C = 6` coarse semantic frames before running unpipelined fine-codebook refinement and vocoding.
- **`breaks_at`:** Violates the `150 ms` conversational latency ceiling on **`9/9` cells**: chunk-blocking lookahead inflates TTFA to `218.4–224.4 ms` at `50 Hz`, `337.4–339.4 ms` at `25 Hz`, and **`576.4–586.4 ms`** at `12.5 Hz` (`1.5×–3.9×` over budget).
- **`salvage`:** Preserves strong acoustic fidelity (`ViSQOL = 4.028–4.258`) and low RTF (`0.11–0.42`).
- **`closeness`:** Requires frame-level pipelining (`DelayRVQ-StreamAudio`) instead of multi-frame chunk blocking.

### 4. Ungrouped Linear 1-Step Delay Pattern (`linear_delay_ungrouped`, `d_q = q`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Assign strictly distinct linear delays `d_q = q` across all `Q` codebooks (`T + Q - 1` steps, MusicGen-style).
- **`breaks_at`:** Breaks the `< 150 ms` conversational ceiling whenever `Q` is large (`Q = 32` fails across ALL frame rates: `208.4 ms` at `50 Hz`, `223.4 ms` at `25 Hz`, `270.4 ms` at `12.5 Hz`) or frame rate is `12.5 Hz` (`163.6–270.4 ms` across all `Q`). Passes only `3/9` cells (`50 Hz Q=8,16` and `25 Hz Q=8`).
- **`salvage`:** Matches Flat AR quality (`ViSQOL = 4.088–4.380`) and runs in real time (`RTF = 0.05–0.21`) for offline or non-interactive generation.
- **`closeness`:** Solved directly by `DelayRVQ-StreamAudio`'s frame-rate-aware grouped stagger (`D_max ∈ {1, 2, 4}`), passing `9/9` cells at `89.0–104.4 ms` TTFA.
