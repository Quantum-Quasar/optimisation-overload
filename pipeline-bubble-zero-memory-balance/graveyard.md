# Graveyard: Rejected Naive Pipeline Partitioning Designs (`ZBMem-PipePart`)

Every rejected design below was implemented and evaluated in `sim.py` with exact dependency-validated discrete-event timelines.

## 1. Naive Single-Stream V-Schedule with Per-Chunk Memory Cap (`(P - s, s + 1)`)
- **Strategy:** Place two virtual chunks (`c0` at depth `s`, `c1` at depth `2P - 1 - s`) on each stage `s` for a *single* forward-then-return stream, capping `c0` in-flight activations at `P - s` and `c1` at `s + 1`.
- **Quantitative Failure Mode:** Because chunk `c1` on stage `P - 1` depends on `F0(P - 1, m)` while `cap_0[P - 1] = 1`, stage `P - 1` permits only **1** microbatch in flight at a time, serializing the entire `2P`-hop V-loop.
  - At `P = 8, M = 16`: makespan blows up to **`159.0`** (`69.81%` bubble vs `6.80%` for `ZBMem-PipePart`), with `3.00×` memory imbalance (`4.5` vs `1.5`).
  - At `P = 32, M = 128`: makespan blows up to **`4319.0`** (`91.11%` bubble vs `3.88%` for `ZBMem-PipePart`), with `11.00×` imbalance (`16.5` vs `1.5`).
- **Why `ZBMem-PipePart` Fixes It:** Using two *independent* opposing streams (DualPipe bidirectional `0 -> P - 1` and `P - 1 -> 0`) eliminates the `F0(P - 1) -> F1(P - 1)` serialization bottleneck while preserving the exact `(P - s) + (s + 1) = P + 1` half-unit uniform memory invariant.

## 2. Unbalanced ZB-H1 (Unidirectional `B_i` / `B_w` Split)
- **Strategy:** Split backward into `B_i` and `B_w` on a unidirectional 1F1B pipeline (`0 -> P - 1`) and use `B_w` to fill cooldown bubbles under the standard 1F1B memory envelope `P - s`.
- **Quantitative Failure Mode:**
  - Retains the exact **`P×` activation memory imbalance** of 1F1B: `8.00×` at `P = 8` (`8.0` vs `1.0`), `16.00×` at `P = 16` (`16.0` vs `1.0`), and **`32.00×`** at `P = 32` (`32.0` vs `1.0`), forcing stage-0 OOM or activation recomputation as `P` scales.
  - Still incurs `22.58%` bubble at `P = 8, M = 16` and `24.41%` at `P = 32, M = 64` (3.27×–3.32× higher bubble than `ZBMem-PipePart`).
- **Salvage:** The `B_i`/`B_w` dependency split (`Bw` depends only on local `Bi`) is reused directly inside `ZBMem-PipePart`.

## 3. Interleaved 1F1B (`v = 2` Virtual Chunks) Without `B_i` / `B_w` Split
- **Strategy:** Assign `v = 2` non-contiguous virtual chunks per physical stage in a unidirectional 1F1B loop to cut bubble ratio by `~1.8×`.
- **Quantitative Failure Mode:**
  - **Increases** bottleneck stage-0 peak activation memory over standard 1F1B by **`+18.8%` to `+23.4%`**: `8.0 -> 9.5` (`P = 8`), `16.0 -> 19.5` (`P = 16`), and `32.0 -> 39.5` (`P = 32`) — **`2.11×` to `2.39×` higher peak memory** than `ZBMem-PipePart` (`4.5`, `8.5`, `16.5`).
  - Retains `1.58×–1.65×` cross-stage memory imbalance and `2.64×–2.89×` higher bubble ratio than `ZBMem-PipePart` (`19.50%` vs `7.47%` at `P = 32, M = 64`, `10.80%` vs `3.88%` at `P = 32, M = 128`).

## 4. Sub-Threshold Bidirectional Scheduling (`M < 2P`)
- **Strategy:** Deploy `ZBMem-PipePart` when global microbatch count `M` falls below the `M >= 2P` zero-bubble threshold (e.g., `P = 16, M = 8`).
- **Quantitative Failure Mode:**
  - At `P = 16, M = 8` (`M = P/2`), `ZBMem-PipePart` makespan is `34.0` vs useful work `24.0`, inflating bubble ratio to **`29.41%`** (vs `7.25%` at `M = 32` and `1.92%` at `M = 128`).
  - As formally proved in `proofs.lean` (`zero_bubble_microbatch_threshold`), whenever `M < 2*(P - 1)` there are strictly fewer `B_w` blocks than pipeline warmup/cooldown slots (`2*(P - 1) - M > 0`).
