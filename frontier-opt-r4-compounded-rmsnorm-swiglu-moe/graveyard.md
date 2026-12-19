# Graveyard: Rejected Naive Compounding & MoE FFN Designs

All failure modes below are deterministically reproduced by `sim.py` (`k=8` active experts, `d=4096`, `d_ff=2048`, `r=64`, BF16) and asserted in `verify.py` / `test_compounded_moe.py`.

---

## 1. `[NOT PROMISING]` Over-Large Delta Rank (`r > r* = 1194.7`, e.g. `r = 1400`)
- **Idea:** Use a very large low-rank delta dimension `r = 1400` in `W_e = W_base + U_e V_e^T` to capture near-full-rank per-expert variance without retraining.
- **Why it breaks (`breaks_at`):** By Theorem `shared_base_delta_flop_dominance`, Shared-Base + Delta beats naive `k`-expert execution iff $k r (d + d_{\text{ff}}) < (k - 1) d d_{\text{ff}}$, giving the exact break-even ceiling $r^* = \frac{(k-1) d d_{\text{ff}}}{k (d + d_{\text{ff}})} = 1194.67$. Past $r^*$, computing `k` delta pairs costs strictly MORE FLOPs and HBM bandwidth than running `k` unfactored experts directly.
- **Verified quantitative failure:** At `r = 1400`, FLOPs and HBM bandwidth regress to **`1.15x` worse** than the unoptimized dense MoE baseline.

---

## 2. `[NOT PROMISING]` Over-Aggressive Gate-First Threshold (`tau = 0.70`)
- **Idea:** Push the SwiGLU early-exit threshold to `tau = 0.70` to skip `77.6%` of channels and chase `9.86x` FLOP/HBM speedup.
- **Why it breaks (`breaks_at`):** Past `tau = 0.25–0.30`, large non-zero `silu(g_j) * u_j` contributions are discarded, destroying layer output fidelity (`RelL2 > 20%`, `SQNR < 14 dB`).
- **Verified quantitative failure:** At `tau = 0.70`, `RelL2 = 0.3063` and `SQNR = 10.28 dB` (vs `RelL2 = 0.0180`, `SQNR = 34.88 dB` at `tau = 0.10`, and exact `274.87 dB` at `tau = 0.00`).

---

## 3. `[NOT PROMISING]` Up-First / Fused Gate+Up GEMM Before Sparsity Check
- **Idea:** Concatenate `[W_gate; W_up]` into a single `2 * d_ff` GEMM (standard HuggingFace/vLLM fusion) and only apply activation sparsity to `W_down`.
- **Why it breaks (`breaks_at`):** Computing `u = x W_up^T` before inspecting `silu(g)` forfeits 100% of Up-projection savings (`50%` of total Up+Down sparsity savings), paying full FLOPs and HBM reads for dead channels whose `u_j` is immediately multiplied by zero.
- **Verified quantitative failure:** Cuts maximum sparsity speedup on the Up+Down pair in half compared to Gate-First Early-Exit (Theorem `gate_first_sparsity_up_down_savings`).

---

## 4. `[NOT PROMISING]` Absorbing RMSNorm `γ` Only Into `W_base` (Forgetting `V_e`)
- **Idea:** Fold RMSNorm scale `γ` into `W_base_fused = W_base diag(γ)` while leaving low-rank delta factors `V_e` unscaled and dropping the runtime `x_hat * gamma` multiply.
- **Why it breaks (`breaks_at`):** Violates Theorem `rmsnorm_commutes_with_base_plus_delta_dot` (`(W_base + U_e V_e^T) diag(γ) != W_base diag(γ) + U_e V_e^T`), silently corrupting every expert delta projection whenever `γ_i != 1`. Exact parity requires folding `γ` into **both** `W_base` and `V_e^T` (`V_e_fused = diag(γ) V_e`).
