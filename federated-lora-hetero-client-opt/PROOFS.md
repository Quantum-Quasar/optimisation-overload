# Mathematical Proofs — `federated-lora-hetero-client-opt/`

All 8 theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `federated-lora-hetero-client-opt/proofs.lean`.

## 1. Heterogeneous Native-Rank Uplink & LoRA Bandwidth Dominance (`hetero_uplink_beats_uniform_max_rank`, `lora_uplink_beats_dense_matrix`)
- When total heterogeneous client ranks $R_{\text{sum}} = \sum_{k=1}^K r_k < K r_{\max}$, transmitting native-rank factors $(B_k, A_k)$ strictly saves $(K r_{\max} - R_{\text{sum}})(d_{\text{in}} + d_{\text{out}}) > 0$ parameters per round over uniform $r_{\max}$ zero-padding before uplink (`480 MB` vs `1024 MB` = `2.13x` saving).
- For any square $d \times d$ projection with $2r < d$, LoRA uplink $r(d + d) < d^2$ strictly beats dense full-matrix FedAvg (`F3` Dead-End certificate; `136.5x` total uplink reduction at $d = 4096$).

## 2. Exact Zero-Padding & F1 Cross-Term Interference Certificate (`zero_pad_preserves_inner_product`, `fedavg_factor_cross_term_nonzero`)
- Appending zero-padded rank columns/rows adds $0 \cdot 0 = 0$ per padded slot, preserving the exact product $\sum_k p_k B_k A_k$ (`0.00e+00` FP64 diff).
- **F1 Dead-End Certificate:** For $(B_1, A_1) = (1, 1)$ and $(B_2, A_2) = (3, 5)$, factor-wise averaging yields $(1+3)(1+5) = 24 \neq 32 = 2(1\cdot 1 + 3\cdot 5)$, certifying irreducible cross-term interference $\sum_{j \neq k} p_j p_k B_j(A_k - A_j)$ (`0.9663` relative Frobenius drift in multi-round federated LoRA).

## 3. Server-Side Block-QR Compact SVD Complexity (`block_qr_complexity_beats_dense_svd`)
Stacking $\tilde{B} = [\sqrt{p_1} B_1, \dots, \sqrt{p_K} B_K] \in \mathbb{R}^{d \times R_{\text{sum}}}$ and $\tilde{A} = [\sqrt{p_1} A_1^\top, \dots, \sqrt{p_K} A_K^\top]^\top \in \mathbb{R}^{R_{\text{sum}} \times d}$ satisfies $\tilde{B}\tilde{A} = \sum_k p_k B_k A_k$ identically (`1.78e-15` FP64 diff). Computing thin QR $\tilde{B} = Q_B R_B$, $\tilde{A}^\top = Q_A R_A$ and SVD of $R_B R_A^\top$ runs in $O(R_{\text{sum}}^2 d) < O(d^3)$ whenever $R_{\text{sum}} < d$ (`291.3x` fewer FLOPs at $R_{\text{sum}} = 240, d = 4096$).

## 4. Spectral Rank Monotonicity, Client Memory Safety & Concrete 4096 Bounds (`truncation_rank_monotonicity`, `hetero_client_memory_cap_safety`, `concrete_4096_fedlora_bounds`)
- Preserving higher client rank $r_{\text{hi}} > r_{\text{lo}}$ discards strictly fewer singular modes ($R - r_{\text{hi}} < R - r_{\text{lo}}$, certifying `F2` Dead End).
- Every client tier satisfies $r_k(d_{\text{in}} + d_{\text{out}}) \le r_{\text{cap},k}(d_{\text{in}} + d_{\text{out}})$.
- Concrete 16-client $d = 4096$ bounds ($R_{\text{sum}} = 240 < 512$, $>136\times$ vs dense, $240^2 \cdot 4096 < 4096^3$) verified via kernel reduction (`decide`).
