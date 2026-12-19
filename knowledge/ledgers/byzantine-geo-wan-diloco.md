# Ledger: Byzantine- & Heterogeneity-Resilient Geo-WAN Training Beyond $\tau = 1$
- **Directory:** `byzantine-geo-wan-diloco/`
- **Audit Section(s):** `Sec 4.6 / Frontier #5`
- **Verification Contract:** `python3 byzantine-geo-wan-diloco/verify.py` (`PASS`)
- **Last Updated:** Wave 15 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `ByzGuard-DelayDiLoCo` (combined stress) | `[PROMISING]` | Loss `0.0451` (ratio `0.0008`, `byz_rep=0.000`) at $\tau=4$, skew $=0.6$, $f/n=0.25$ sign-flip | Deterministic sim | Requires active honest majority $2f_{\text{act}} < m_{\text{act}}$ |
| Staleness-damped step + SCAFFOLD | `[PROMISING]` | $\tau=4$: `0.0042` vs `39.61` (`DC-StreamDiLoCo`); $\tau=8$: `0.2110` vs `2.06e7` div | Deterministic sim | Breaks past extreme $\tau$ without damping |
| Non-IID minority preservation | `[PROMISING]` | Minority err `0.0074` at skew $=0.7$ vs `0.5224` (`CoordMedian`, `70.6×` lower) | Deterministic sim | Preserves minority domains via outer control variates |
| WAN wall-clock hiding ($\tau=4$) | `[PROMISING]` | `89.1%` WAN hidden, `67.0%` MFU, `609.3×` vs `SyncDDP` | Analytical+sim | Assumes 1 Gbps / 180 ms RTT geo-WAN |
| Lean 4 Byzantine Quorum Proofs | `[PROMISING]` | `11` pure `Init` theorems (`0 sorry`, `0` custom axioms) | Machine-checked | Covers quorum, trimmed-mean, damping, WAN hiding |
| Unweighted async / `DC-StreamDiLoCo` ($\tau \ge 4$) | `[NOT PROMISING]` | Unweighted diverges `2.91e5–2.06e7`; DC-Stream stalls `39.61–68.84` | Deterministic sim | Unbounded stale gradient + skew amplification |
| Naive Coordinate-Wise Median | `[NOT PROMISING]` | Minority err `0.5224` at skew $=0.7$; stalls `25.07` at $f/n=0.40$ | Deterministic sim | Discards minority-domain honest updates |
| Byzantine majority ($f/n \ge 0.50$) | `[NOT PROMISING]` | Diverges to `4.59e9` at $f/n=0.51$ | Deterministic sim | Classical impossibility cliff ($2f \ge n$) |
| Combined $f/n=0.25$ + 20% disconnect | `[NOT PROMISING]` | `byz_rep=1.000`, loss `91.36` (sign-flip) / `745.08` (scaled) | Deterministic sim | Random drops push effective $f / (n - d) \ge 0.50$ |

## Reusable Verified Primitives (For Other Problems)
- **`staleness_damped_lr(eta0, alpha, tau)`**: Monotonic damping $\eta_0 / (1 + \alpha \tau)$ with Lean 4 stability proof (`byzantine-geo-wan-diloco/algorithms.py`, `proofs.lean`).
- **`trimmed_mean` + `geometric_median` hybrid**: Sybil-immune robust aggregator preserving minority-domain variance (`byzantine-geo-wan-diloco/algorithms.py`).
- **Byzantine Quorum Lean 4 Proofs**: 11 pure `Init` theorems formalizing $2f < n$ necessity, trim breakdown $k \ge f$, and multi-round WAN hiding (`byzantine-geo-wan-diloco/proofs.lean`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Any symmetric Byzantine-resilient aggregator at $f/n \ge 0.50$.
  - **`breaks_at`:** `f/n = 0.51` (exact theoretical cliff $2f \ge n$); all aggregators diverge to `4.59e9`.
  - **`salvage`:** `trimmed_mean` and reputation gating remain effective whenever $2f < n$.
  - **`closeness`:** Requires trusted root-of-truth validation data or cryptographic attestation to break $f \ge n/2$.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Un-damped async / `DC-StreamDiLoCo` outer updates under non-IID skew $=0.6$.
  - **`breaks_at`:** $\tau \ge 4$ (`UnweightedAsync` `2.91e5`, `DC-StreamDiLoCo` `39.61`).
  - **`salvage`:** Fisher EMA delay compensation works at $\tau = 1$ with low skew.
  - **`closeness`:** Add $\eta(\tau)=\eta_0/(1+\alpha\tau)$ damping + SCAFFOLD outer control variates.
- **`kind`:** `counterexample`
  - **`strategy`:** `ByzGuard-DelayDiLoCo` at nominal $f/n=0.25$ with `disconnect_prob=0.20` random worker drops.
  - **`breaks_at`:** Intermittent drops shrink active honest count so effective $f_{\text{act}}/m_{\text{act}}$ spikes past `0.50`, flipping the round-$r=3$ anchor (`byz_rep=1.000`).
  - **`salvage`:** Without simultaneous anchor inversion (`disconnect_prob=0.0`), `byz_rep=0.000` and loss `0.0451`.
  - **`closeness`:** Wait for quorum size $m_{\text{act}} > 2 f_{\max} + \text{margin}$ before updating reputation EMAs.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Add quorum-size gating to freeze reputation updates whenever $m_{\text{act}} < n - d_{\max}$.
- [ ] Combine `ByzGuard-DelayDiLoCo` with `Hadamard-DeMo-DiLoCo` 2-bit compression.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 4.6 (Frontier #5):** `[Empirical Note — Promising]` `ByzGuard-DelayDiLoCo` breaks the $\tau \ge 2$ staleness and skew $\ge 0.40$ walls (`0.0451` loss at $\tau=4$, skew $=0.6$, $f/n=0.25$ sign-flip; `89.1%` WAN hidden, `609.3×` vs `SyncDDP`), backed by 11 Lean 4 theorems.
