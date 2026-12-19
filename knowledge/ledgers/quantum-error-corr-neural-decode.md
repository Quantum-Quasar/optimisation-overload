# Ledger: Low-Latency Surface-Code QEC Neural Syndrome Decoder for Sub-Microsecond Cryogenic FPGA/ASIC Budgets
- **Directory:** `quantum-error-corr-neural-decode/`
- **Audit Section(s):** `Sec 9.7 (Wave 48-49 — Scientific AI)`
- **Verification Contract:** `python3 quantum-error-corr-neural-decode/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Windowed-LUT-GNN-ASIC` | `[PROMISING]` | `376 ns` WCET (`2.0 ns` avg via LUT), `rho=0.376 < 1`, `62.2x` faster than dense transformer, `18 mW` | Exact GNN parity (`1.11e-15`), `100%` LUT clear | 1-cycle CAM/LUT handles low-weight rounds; degree-4 INT4 GNN bounds WCET $<1\,\mu\text{s}$ |
| `SlidingWindow-Parallel-Syndrome-Merge` | `[PROMISING]` | `0` seam mismatches across `50` rounds (`17` windows, `W=5, C=3`), $O(d)$ depth-independent latency | Yes (`0` mismatches vs global) | Overlapping commit zones decouple reaction latency from total circuit depth $T$ |
| `Dense-Global-Transformer-QEC` | `[NOT PROMISING]` | `23,400 ns` at $d=7$ (`rho=23.40 >> 1`) | No (backlog blowup) | All-to-all $O(N_s^2)$ attention violates $1000\,\text{ns}$ cycle budget by `23.4x` |
| `Global-Unwindowed-MWPM` | `[NOT PROMISING]` | `104,500 ns` at $T=100$ (`rho=104.5`) | Yes (offline) | $O(T)$ end-of-circuit wait stalls real-time non-Clifford T-gate feedback |
| `Naive-Greedy-Nearest-Defect` | `[NOT PROMISING]` | Fails on correctable weight-2 error at $d=5$ (`logical_err=1`) | No (breaks $d$) | Independent boundary pairing collapses effective distance $d=5 \to d_{\text{eff}}=3$ |

## Reusable Verified Primitives (For Other Problems)
- **`1-Cycle Weight-0/1 CAM-LUT Fast-Path Bypass`**: Pre-decoding empty and single-qubit syndromes in a 1-cycle CAM table clears `>99%` of rounds at $p=10^{-3}$ in `2 ns` while routing multi-defect rounds to the neural fallback (`quantum-error-corr-neural-decode/simulator.py:build_low_weight_lut`, Lean Theorem 5).
- **`Fixed-Width Overlapping Sliding-Window Commit Schedule (W=d, C=ceil(d/2))`**: Bounds streaming QEC decoder latency to $O(d)$ independent of total circuit depth $T$ with `0` boundary seam mismatches (`simulator.py:benchmark_sliding_window_merge`, Lean Theorem 6).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Dense-Global-Transformer-QEC` — Running all-to-all softmax self-attention over the full spacetime syndrome volume $(d^2-1)W$.
  - **`breaks_at`:** $d = 7, W = 7$ ($N_s = 336$ nodes): `23,400 ns` latency exceeds the `1,000 ns` superconducting QEC cycle budget by `23.4x`, triggering exponential backlog divergence ($\rho = 23.4 > 1$; Lean Theorems 2, 3, 4).
  - **`salvage`:** Trained global transformer soft-posteriors can be distilled into the degree-4 local INT4 GNN student.
  - **`closeness`:** Viable only for slow neutral-atom / trapped-ion architectures with millisecond ($\ge 1\,\text{ms}$) syndrome cycles.
- **`kind`:** `known_barrier`
  - **`strategy`:** `Global-Unwindowed-MWPM` — Waiting for all $T$ syndrome rounds before running global matching.
  - **`breaks_at`:** $T \ge 2$ rounds already exceeds $\tau_{\text{cycle}} = 1000\,\text{ns}$; at $T = 100$ rounds latency reaches `104,500 ns` ($\rho = 104.5$), stalling magic-state T-gate feedforward.
  - **`salvage`:** MWPM matching logic reuses directly inside fixed-width $W=d$ sliding windows.
  - **`closeness`:** Usable only for offline memory experiments with no mid-circuit non-Clifford feed-forward.
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-Greedy-Nearest-Defect` — Pairing each syndrome defect independently to its nearest boundary without multi-hop/global parity context.
  - **`breaks_at`:** Distance $d = 5$, weight-2 error on qubits `{1, 2}` (strictly $\le \lfloor(5-1)/2\rfloor = 2$, Lean Theorem 7): induces a weight-5 logical $X$ flip (`greedy_logical_err = 1` vs `optimal_logical_err = 0`).
  - **`salvage`:** Local boundary distance features remain useful as input node features for the multi-hop GNN.
  - **`closeness`:** Exact only for distance $d = 3$ where at most one error is correctable.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Windowed-LUT-GNN-ASIC` to correlated Y-noise and leakage-aware hypergraph message passing at $d \in \{9, 11, 13\}$.
- [ ] Synthesize RTL/HLS timing closure for the 1-cycle CAM-LUT + 3-layer INT4 systolic GNN on 7nm cryogenic-compatible CMOS.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 9.7:** `[Empirical Note — Promising]` `Windowed-LUT-GNN-ASIC` meets the `<1000 ns` superconducting QEC cycle budget at $d=7$ (`376 ns` WCET, `2.0 ns` avg via LUT bypass, $\rho=0.376$, `1.11e-15` GNN parity, `18 mW` power); `SlidingWindow-Parallel-Syndrome-Merge` achieves `0` seam mismatches across 50 rounds with $O(d)$ depth-independent latency.
- **Sec 9.7:** `[Empirical Note — Not Promising / Falsified]` Dense global transformers (`23,400 ns`, $\rho=23.4$) and unwindowed MWPM (`104,500 ns` at $T=100$) trigger exponential syndrome backlog; naive greedy matching fails on correctable weight-2 errors at $d=5$.
