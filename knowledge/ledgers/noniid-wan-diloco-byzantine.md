# Ledger: Non-IID Byzantine-Resilient High-Staleness Geo-WAN DiLoCo (Frontier #5)
- **Directory:** `noniid-wan-diloco-byzantine/`
- **Audit Section(s):** `Section 4.6.3` (Wave 15 Frontier #5)
- **Verification Contract:** `python3 noniid-wan-diloco-byzantine/verify.py` (`PASS`)
- **Last Updated:** Wave 15 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ByzGuard-SCAFFOLD-DiLoCo`** (SD-TRDC + Robust SCAFFOLD + WHT-INT4-EF + TrimMean-f + Cached Disconnects) | `[PROMISING]` | 0% divergence across $\tau \in \{1,2,3,4\}$ (`2.5169–2.5808` nats, `+0.0589` spread) under `skew=0.75`, `15%` disconnects, $f=2/8$ `100x` sign-flip where `DC-StreamDiLoCo` diverges (`50.0`); `16R` `tau=3` `f=4/16`: `2.5284` nats; `752.9x` WAN BW reduction, `100.0%` WAN hiding, `51.74%–51.80%` MFU (`9.0x–284.8x` vs. `SyncDDP`) | Exact FP64 parity `<1e-13` for WHT/EF; 12 Lean 4.36.0 core theorems (`0 sorry`); approximate LM trajectory | Requires $2f < k$ active quorum (guaranteed by $3f < n$ with up to $d \le f$ disconnects); coordinate-wise trim slightly trails GeoMed on coordinated ALIE (`+0.0810` nats). |
| **`GeoMed-Hadamard-DiLoCo`** (Weiszfeld $\ell_2$ Geometric Median in WHT Space + SD-TRDC + Robust SCAFFOLD) | `[PROMISING]` | 0% divergence across $\tau \in \{1,2,3,4\}$ (`2.5826–2.6276` nats on 8R sign-flip); beats `ByzGuard` by `-0.0810` nats on ALIE (`2.4627` vs. `2.5437`; `DC-StreamDiLoCo` explodes to `131.09`) and by `-0.0411` nats on `16R` `tau=3` (`2.4873` vs. `2.5284`); `51.49%–51.68%` MFU | Exact $\ell_2$ Parseval invariance (`<1e-13`); 12 Lean 4.36.0 core theorems | `~3x` higher server aggregation overhead than `TrimMean-f` (`0.55s` vs. `0.18s` per round at 8R, still `<0.4%` of round compute). |
| **Naive Arithmetic Mean Under Single `100x` Sign-Flip Worker (`F1`)** | `[NOT PROMISING]` | Catastrophic divergence to `25,891.32` nats (`div=True`) even at $\tau=0$, IID (`skew=0.0`), `0%` disconnects with $f=1/8$ vs. `1.4705` nats for `ByzGuard` | Empirical falsification + Lean 4 breakdown bound | Zero Byzantine breakdown point ($f/n = 0$); unbounded error linear in $\|\Delta_{\text{byz}}\|$. |
| **Uncompensated High-Staleness ($\tau \ge 3$) `DC-StreamDiLoCo` Under Non-IID Skew $\ge 0.40$ (`F2`)** | `[NOT PROMISING]` | Even with `f=0` Byzantine and `0%` disconnects, diverges to `55.3940` nats ($\tau=3$) and `64.7200` nats ($\tau=4$) at `skew=0.75`, vs. `2.3786 / 2.4677` nats for `ByzGuard` | Empirical falsification + Lean 4 instability witness | Undamped Nesterov ($\beta=0.9$) + unclipped Fisher DC violates contraction whenever $\tau \eta L > 1$ (`undamped_high_tau_instability_witness`). |
| **Dropping Slow/Disconnected Regions Completely (`F3`)** | `[NOT PROMISING]` | Permanent distribution bias under `25%` asymmetric disconnects + `skew=0.85`: worst-domain `2.7365` nats (spread `0.5270`) vs. `2.6254` nats (spread `0.3843`, `-27.1%`) with `ByzGuard` cached-disconnect + SCAFFOLD | Empirical falsification + Lean 4 bias theorem | Dropping a region with $\zeta_{\text{off}} \neq 0$ leaves permanent non-zero gradient bias $-\zeta_{\text{off}}$ (`disconnect_drop_bias_nonzero`). |
| **Unrotated INT4 Outer Pseudo-Grad + Coordinate-Wise Median (`F4`)** | `[NOT PROMISING]` | Degrades end-to-end loss by `+0.1678` nats (`2.6847` vs. `2.5169` at $\tau=2$) and suffers `4.81x` higher aggregation MSE on $\pm 12\sigma$ outliers (`0.011029` vs. `0.002295` for `WHT-INT4 + TrimMean-f`) | Exact MSE comparison + empirical training | Heavy-tailed coordinates saturate INT4 clipping in raw basis; coordinate-wise median amplifies quantization variance without WHT incoherence. |

## Reusable Verified Primitives (For Other Problems)
- **`staleness_damped_trdc`** (`noniid-wan-diloco-byzantine/primitives.py` + `proofs.lean:staleness_damped_contraction`): Adaptive $1/(1+\tau)$ outer LR/momentum damping + trust-region norm-capped Fisher delay compensation (`<= 0.30 ||Delta||_2`). Guarantees strict contraction $\tau \eta L < (\tau+1)D$ for all $\tau \ge 1$.
- **`coord_trimmed_mean` in WHT Space** (`primitives.py` + `proofs.lean:trimmed_mean_honest_hull_bounds`, `trimmed_mean_bounded_deviation`): Coordinate-wise $f$-trimmed mean directly on Hadamard-rotated quantized payloads; certified honest convex-hull containment $[L_j, U_j]$ whenever $2f < k$.
- **`weiszfeld_geometric_median` in WHT Space** (`primitives.py` + `proofs.lean:hadamard_parseval_energy_2d`): Rotation-invariant $\ell_2$ geometric median operating in orthonormal WHT space (`<1e-13` Parseval norm invariance), resilient to omnidirectional ALIE attacks.
- **`wht_int4_quantize_ef`** (`primitives.py`): Blockwise randomized Walsh-Hadamard INT4 quantization with exact FP64 error-feedback conservation (`q + e_new = a`, `<1e-13`) and `3.7647x` compression vs. BF16 (`4.25` bits/param).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Standard arithmetic mean aggregation of outer DiLoCo pseudo-gradients without Byzantine filtering (`F1`).
  - **`breaks_at`:** Single corrupted worker ($f = 1/8$, `-100x` sign-flip) even at $\tau = 0$, IID (`skew=0.0`), `0%` disconnects (`25,891.32` nats divergence vs. `1.4705` nats for `ByzGuard`).
  - **`salvage`:** Arithmetic mean remains optimal (minimum variance) strictly inside trusted single-datacenter fault-free domains ($f=0$).
  - **`closeness`:** Requires $f=0$ (cryptographic/hardware attestation of all regions) or replacing mean with `TrimMean-f` / `GeoMed` ($2f < k$).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Prior Loop-2 `DC-StreamDiLoCo` (unclipped diagonal Fisher EMA delay compensation + undamped outer Nesterov $\beta=0.9$) under high staleness $\tau \ge 3$ and non-IID skew $\ge 0.40$ (`F2`).
  - **`breaks_at`:** $\tau \in \{3, 4\}$ full outer rounds at `skew=0.75` even with $f=0$ Byzantine and `0%` disconnects: diverges to `55.3940` nats ($\tau=3$) and `64.7200` nats ($\tau=4$) vs. `2.3786 / 2.4677` nats for `ByzGuard-SCAFFOLD-DiLoCo`.
  - **`salvage`:** Diagonal Fisher EMA remains useful when decayed by $1/(1+\tau)$ and trust-region capped (`staleness_damped_trdc`).
  - **`closeness`:** Still works at $\tau \le 1$ under near-IID data (`skew < 0.20`) as shown in `diloco-demo-comms/`.

- **`kind`:** `gap`
  - **`strategy`:** Dropping slow or intermittently disconnected regions completely from outer rounds without cached updates or regional control variates (`F3`).
  - **`breaks_at`:** `25%` asymmetric regional disconnect rate under `skew=0.85` (`tau=2, f=0`): worst-domain validation loss degrades to `2.7365` nats with `0.5270` nat cross-domain spread (`+0.1111` nats worse worst-domain and `+37.1%` wider spread than `ByzGuard`).
  - **`salvage`:** Non-blocking quorum execution (eliminating barrier stalls on disconnects) is preserved when paired with staleness-decayed cached updates + SCAFFOLD control variates.
  - **`closeness`:** Harmless only under uniform IID data (`skew = 0.0`) or strictly symmetric outage probabilities across identical data shards.

- **`kind`:** `false_step`
  - **`strategy`:** Unrotated blockwise INT4 quantization of outer pseudo-gradients combined with coordinate-wise median aggregation (`F4`).
  - **`breaks_at`:** Heavy-tailed $\pm 12\sigma$ outlier tensors (`block_size=64`): `4.81x` higher aggregation MSE (`0.011029` vs. `0.002295` for `WHT-INT4 + TrimMean-f`) and `+0.1678` nats worse end-to-end validation loss (`2.6847` vs. `2.5169` at $\tau=2$).
  - **`salvage`:** Blockwise INT4 wire format (`4.25` bits/param) is preserved identically once preceded by orthonormal randomized WHT (`wht_rotate`) and Error Feedback.
  - **`closeness`:** Only approaches WHT parity on strictly bounded, sub-Gaussian pseudo-gradients with zero outlier coordinates.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ByzGuard-SCAFFOLD-DiLoCo` to dynamic/adaptive $f$ estimation (unknown Byzantine count via spectral/norm outlier detection) when $f$ varies over time.
- [ ] Evaluate composition with FP8/MXFP4 inner-loop training (`mxfp4-hadamard-training/`) to verify zero dynamic-range collision between inner WHT-FP4 and outer `WHT-INT4-EF`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6.3:** `[Empirical Note — Promising]` Wave 15 (`noniid-wan-diloco-byzantine/`) breaks the $\tau \ge 2$ divergence wall of `DC-StreamDiLoCo` via `ByzGuard-SCAFFOLD-DiLoCo` and `GeoMed-Hadamard-DiLoCo`: `0%` divergence across $\tau \in \{1,2,3,4\}$ under `skew=0.75`, `15%–25%` disconnects, and $f < n/3$ Byzantine workers (`100x` sign-flip & ALIE), achieving `752.9x` WAN bandwidth reduction, `100.0%` WAN hiding, and `51.74%–51.80%` effective MFU across 1G/10G/40G geo-WAN links (`9.0x–284.8x` vs. `SyncDDP`), backed by 12 pure Lean 4.36.0 core theorems (`0 sorry`).
- **Section 4.6.3:** `[Empirical Note — Not Promising / Falsified]` Naive mean collapses under a single `100x` sign-flip worker (`25,891.3` nats); uncompensated $\tau \ge 3$ `DC-StreamDiLoCo` diverges at `skew=0.75` even with $f=0$ (`55.4–64.7` nats); dropping disconnected regions creates permanent worst-domain bias (`+0.111` nats, `+37%` domain spread); unrotated INT4 + coord-median suffers `4.81x` worse $\pm 12\sigma$ outlier MSE than `WHT-INT4 + TrimMean-f`.
