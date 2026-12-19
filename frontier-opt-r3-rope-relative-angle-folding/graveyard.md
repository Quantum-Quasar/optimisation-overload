# Falsification Graveyard — `frontier-opt-r3-rope-relative-angle-folding`

Documented failed/naive designs with exact quantitative failure modes.

## 1. FP32 Un-Anchored Textbook Chebyshev Recurrence (`c_{m+1} = 2 c_1 c_m - c_{m-1}`)
- **Failure Mode:** For low RoPE frequencies ($\theta_j \approx 10^{-4}$), $2\cos\theta_j \approx 2 - 10^{-8}$, so `2*c_1*c_m - c_{m-1}` suffers severe $O(m^2 \epsilon_{\text{fp32}})$ catastrophic cancellation and unit-circle drift.
- **Quantitative Impact:** Verified in `sim.py`: max trig error reaches **`2.00e-3`** at `S = 256`, **`3.15e-2`** at `S = 1024`, and **`4.36e-1`** at `S = 4096` (completely corrupting long-context attention!).
- **Salvage:** Run the cancellation-free **Reinsch–Chebyshev** difference recurrence (`dc = dc - alpha * c; c = c + dc`, where $\alpha = 4\sin^2(\theta/2)$) in FP64 (achieving **`4.78e-13`** at `S = 4096` with zero re-anchors), then cast final table entries to BF16/FP16 if needed.

## 2. FP64 Textbook Chebyshev Without Cancellation-Free Reinsch Form
- **Failure Mode:** Even in FP64, textbook `2*c_1*c_m - c_{m-1}` loses ~6 decimal digits of precision at `S = 4096` on the smallest RoPE frequencies due to subtracting `2*c_1*c_m` and `c_{m-1}` near `1.0`.
- **Quantitative Impact:** Verified in `sim.py`: max trig error is `3.46e-12` at `S = 256`, `5.52e-11` at `S = 1024`, and **`7.94e-10`** at `S = 4096` — **1,661× worse** than Reinsch–Chebyshev (`4.78e-13`) at the exact same transcendental count (`128` calls).
- **Salvage:** Always use Reinsch–Chebyshev (`reinsch_chebyshev_equivalence` formally proven in `proofs.lean`).

## 3. Unsigned Relative-Distance Lookup (`sin(|n - m| θ)` Without `sign(n - m)`)
- **Failure Mode:** Caching only positive distances $\Delta \ge 0$ and indexing `sin_rel[|n - m|]` without multiplying by `sign(n - m)` violates $\sin(-\Delta\theta) = -\sin(\Delta\theta)$ across the entire causal lower triangle ($n < m$).
- **Quantitative Impact:** Verified in `sim.py`: produces max attention logit error **`47.27`** (catastrophic divergence vs `1.23e-13` exact parity).
- **Salvage:** Apply even/odd symmetry explicitly: `cos(-Δ) = cos(Δ)`, `sin(-Δ) = -sin(Δ)`.

## 4. Baking Absolute RoPE Positions Into Shared Prefix KV Caches
- **Failure Mode:** Standard RoPE caches $R_n k_n$ directly. When a cached prompt prefix of `P = 2048` tokens is reused at a new offset (e.g. after a system prompt or multi-turn edit), every cached key must be un-rotated and re-rotated.
- **Quantitative Impact:** Costs `6 * P * (d/2) = 786,432` FLOPs per head (**`25,165,824` FLOPs** across 32 heads) plus full KV-cache memory bandwidth round-trips.
- **Salvage:** Store unrotated $K$ and fold $R_{n-m}$ dynamically via `rope_inner_product_relative_folding` (`0` key re-rotations, `5.39e-13` parity).
