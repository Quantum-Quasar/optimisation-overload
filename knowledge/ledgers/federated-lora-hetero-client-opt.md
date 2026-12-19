# Ledger: Bandwidth-Optimal Federated LoRA Fine-Tuning Across Heterogeneous-Rank Edge Clients (Zero-Padding SVD)
- **Directory:** `federated-lora-hetero-client-opt/`
- **Audit Section(s):** `Wave 41 — Bandwidth-Optimal Federated LoRA Fine-Tuning Across Heterogeneous-Rank Edge Clients with Zero-Padding SVD Aggregation`
- **Verification Contract:** `python3 federated-lora-hetero-client-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 41 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`FlexLoRA-ZeroPad-SVD`** (Exact Product Aggregation + Optimal Truncated SVD Redistribution) | `[PROMISING]` | **`0.000000`** aggregation drift (vs `0.9663` F1), **`102.5x`** lower final MSE vs F1 (`0.000047` vs `0.004818`) & **`31.4x`** lower vs F2 (`0.001474`) | **Yes** (`0.00e+00` zero-pad diff; 8 Lean 4 theorems verified) | Requires trusted/clipped client updates; Byzantine unclipped outliers need robust median/trimmed SVD |
| **`SubspaceQR-BandwidthOpt`** (Native-Rank Uplink + Stacked Block-QR Compact SVD + Residual Feedback) | `[PROMISING]` | **`480.0 MB/rnd`** total uplink (**`2.13x`** less than F1 `1024 MB`, **`136.5x`** less than F3 `65536 MB`; **`64.0x`** faster WAN `10.24` vs `655.36 s`), **`291.3x`** fewer server SVD FLOPs (`0.00343` ratio) | **Yes** (`1.78e-15` FP64 parity vs dense exact sum) | Breaks when total cohort rank sum $R_{\text{sum}} \ge d$ (where dense SVD becomes cheaper than stacked QR) |
| **`Naive-FedAvg-FactorMean`** (F1) | `[NOT PROMISING]` | `0.9663` aggregation drift, `0.004818` final MSE (`102.5x` worse), `1024.0 MB/rnd` uplink (`2.13x` wasted) | Yes | Factor-wise averaging $(\sum p_k B_k)(\sum p_k A_k)$ injects nonzero cross-term interference (`fedavg_factor_cross_term_nonzero`) |
| **`Uniform-MinRank-Truncation`** (F2) | `[NOT PROMISING]` | `0.001474` final MSE (`31.4x` worse) | Yes | Clamping all clients to $r_{\min}=4$ discards high-rank spectral modes (`truncation_rank_monotonicity`) |
| **`Dense-FullMatrix-FedAvg`** (F3) | `[NOT PROMISING]` | `65536.0 MB/rnd` uplink (`136.5x` worse), `655.36 s/rnd` WAN time (`64.0x` slower) | Yes | Uploading full $d \times d$ deltas saturates 50 Mbps edge WAN uplinks (`lora_uplink_beats_dense_matrix`) |

## Reusable Verified Primitives (For Other Problems)
- **`block_qr_svd_aggregate` (`federated-lora-hetero-client-opt/simulator.py`)**: Exact $O(R_{\text{sum}}^2 d)$ stacked thin-QR + compact SVD aggregator for heterogeneous-rank low-rank matrix sums (`1.78e-15` FP64 parity, `291.3x` FLOPs reduction at $d=4096$).
- **`fedavg_factor_cross_term_nonzero` (`federated-lora-hetero-client-opt/proofs.lean`)**: Machine-checked Lean 4.36.0 algebraic counterexample proving naive factor-wise LoRA averaging is biased.
- **`hetero_uplink_beats_uniform_max_rank` & `block_qr_complexity_beats_dense_svd` (`federated-lora-hetero-client-opt/proofs.lean`)**: Reusable bandwidth and server-SVD complexity certificates.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Naive factor-wise FedAvg on zero-padded LoRA adapters (`Naive-FedAvg-FactorMean`, $\bar{B}\bar{A}$).
  - **`breaks_at`:** Cross-term interference $\sum_{j\neq k} p_j p_k B_j(A_k - A_j)$ produces `0.9663` relative Frobenius drift per round and `102.5x` higher final MSE (`0.004818` vs `0.000047`), while also wasting `2.13x` uplink bandwidth (`1024` vs `480 MB`).
  - **`salvage`:** Zero-padding algebra itself is exact when applied to the *product* sum $\sum_k p_k B_{\text{pad},k} A_{\text{pad},k}$ (or equivalently via `block_qr_svd_aggregate`).
  - **`closeness`:** Only unbiased if all clients freeze $A_k = A_0$ identically (FFA-LoRA) and train only $B_k$, halving adapter expressivity.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Truncating all heterogeneous clients down to the lowest-tier device rank $r_{\min} = 4$ (`Uniform-MinRank-Truncation`).
  - **`breaks_at`:** On rank-32 adaptation targets, truncating 12 higher-tier clients ($r \in \{8, 16, 32\}$) to $r=4$ leaves `28` unrepresented singular modes per step, worsening final MSE `31.4x` (`0.001474` vs `0.000047`).
  - **`salvage`:** Rank-4 adapters remain optimal *specifically* for the lowest-tier edge devices once high-tier devices retain $r \in \{8, 16, 32\}$ via `FlexLoRA-ZeroPad-SVD`.
  - **`closeness`:** Only competitive when the true downstream task adaptation is intrinsically ultra-low-rank ($r^* \le 4$).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Uploading full $d \times d$ weight updates (`Dense-FullMatrix-FedAvg`) to avoid low-rank aggregation complexity.
  - **`breaks_at`:** Across `128` $4096 \times 4096$ FP16 layers and `16` clients, uplink explodes to `65536.0 MB/round` (`4096 MB/client`), taking `655.36 s/round` over 50 Mbps WAN (`64.0x` slower than `10.24 s`).
  - **`salvage`:** Full-rank aggregation semantics are preserved *without* dense upload via `SubspaceQR-BandwidthOpt`.
  - **`closeness`:** Viable only in single-rack InfiniBand datacenter training (`>400 Gbps`), never over edge WANs.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `SubspaceQR-BandwidthOpt` with INT8/FP4 quantized uplink factors to cut straggler WAN time from `10.24 s` to `<3 s/round`.
- [ ] Add randomized power-iteration Sketch-SVD fallback when cohort size $K$ pushes $R_{\text{sum}} > d/2$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 41 (Bandwidth-Optimal Heterogeneous-Rank Federated LoRA):** `[Empirical Note — Promising]` `FlexLoRA-ZeroPad-SVD` + `SubspaceQR-BandwidthOpt` eliminates naive FedAvg cross-term drift (`0.000000` vs `0.9663`), cuts final MSE `102.5x` vs naive FedAvg and `31.4x` vs uniform $r_{\min}=4$, slashes uplink `2.13x` vs uniform $r_{\max}$ (`480` vs `1024 MB/rnd`) and `136.5x` vs dense FedAvg (`65536 MB/rnd`, `64x` faster WAN), and reduces server SVD FLOPs `291.3x` (`1.78e-15` FP64 parity; 8 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Factor-wise FedAvg suffers `96.6%` drift, uniform $r_{\min}=4$ loses `31.4x` accuracy, and dense FedAvg stalls WAN rounds at `655.4 s`.
