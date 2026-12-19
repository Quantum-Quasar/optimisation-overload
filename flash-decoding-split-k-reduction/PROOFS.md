# Formal Derivations & Proofs: `flash-decoding-split-k-reduction`

All 10 wave-quantization, scratchpad-scaling, and tree-reduction theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms)** in `proofs.lean`.

## 1. SM Wave Quantization & Tail-Wave Penalty
Launching $W = B \cdot H_{kv} \cdot P$ Stage-1 CTAs on a GPU with $S$ SMs executes $\lceil W / S \rceil = (W + S - 1) / S$ waves. When $W = k \cdot S$, execution takes exact $k$ full waves (`exact_wave_quantization`); exceeding $k \cdot S$ by even 1 CTA forces $k + 1$ waves (`tail_wave_penalty_on_overflow`), creating a tail-wave bubble. On H100 ($S=132$), $B=1, H_{kv}=8, P=1$ uses `< 7%` of SMs (`h100_no_splitk_under_7pct_util`), while wave-quantized $P=16$ launches `128` CTAs in `1` wave (`> 96%` SM utilization, `h100_wave_quantized_16_single_wave`).

## 2. Stage-2 Scratchpad Scaling & Tree LSE Exactness
Stage-2 scratchpad traffic scales linearly with $P$ (`scratchpad_strictly_increasing_in_P`), so over-splitting $P = 2048$ vs $P = 16$ inflates scratchpad I/O by exact $128\times$ (`oversplit_scratchpad_128x`).

Pairwise tree online LSE merges pairs $(O_0, m_0, \ell_0)$ and $(O_1, m_1, \ell_1)$ via $m_{\text{new}} = \max(m_0, m_1)$, $w_i = \ell_i e^{m_i - m_{\text{new}}} \in (0, \ell_i]$, $O_{\text{new}} = (w_0 O_0 + w_1 O_1)/(w_0 + w_1)$. Depth is $\lceil \log_2 P \rceil$ (`tree_depth_exp_growth`, `tree_depth_strictly_less_linear`) with zero overflow (`0.00e+00` FP64 parity).

## 3. Machine-Checked Theorem Index (`proofs.lean`)
1. `exact_wave_quantization`
2. `splitk_token_conservation`
3. `h100_no_splitk_under_7pct_util`
4. `scratchpad_strictly_increasing_in_P`
5. `oversplit_scratchpad_128x`
6. `tree_depth_exp_growth`
7. `tree_depth_strictly_less_linear`
8. `tail_wave_penalty_on_overflow`
9. `split_len_monotone_decreasing`
10. `h100_wave_quantized_16_single_wave`
