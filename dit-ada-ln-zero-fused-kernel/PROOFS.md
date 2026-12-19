# Formal Proofs: DiT Adaptive LayerNorm-Zero Modulation Fusion & Timestep-Cache Reuse

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Summary of Proven Theorems

1. **`fused_hbm_exact_3x_reduction`**: Proves single-pass fused AdaLN-Zero (`2*N*D`) achieves an exact $3\times$ HBM traffic reduction over unfused eager ops (`6*N*D`).
2. **`fused_hbm_strictly_less`**: Strict inequality `2*N*D < 6*N*D` for all $N > 0, D > 0$.
3. **`fused_hbm_exact_savings`**: Exact HBM elements saved per AdaLN-Zero stage equals `4*N*D`.
4. **`broadcast_first_exact_N_blowup`**: Proves Dead End D3 (`PerToken-ModMLP-BroadcastFirst`) inflates modulation MLP FLOPs by an exact factor of $N$.
5. **`broadcast_first_1024x_blowup_concrete`**: Concrete DiT-XL/2 ($N=1024, D=1152$) proves $>1000\times$ FLOPs blowup when broadcasting before projection.
6. **`timestep_cache_exact_savings`**: Exact modulation-MLP FLOPs saved by caching $(T - T_{\text{comp}})$ steps equals $(T - T_{\text{comp}}) \cdot C$.
7. **`timestep_cache_at_least_50pct_savings`**: When $2 T_{\text{comp}} \le T$, timestep caching saves at least $50\%$ of modulation-MLP compute.
8. **`zero_gate_init_identity`**: AdaLN-Zero initialization ($\alpha = 0$) leaves the residual stream an exact identity ($x + 0 \cdot y = x$).
9. **`total_block_hbm_monotone`**: Total HBM traffic across $L$ DiT blocks is monotone in per-block traffic.
10. **`lipschitz_drift_monotone`**: Scaled Lipschitz output perturbation bound is monotone in conditioning drift $\Delta c$.
