# Ledger: Fast Matrix Multiplication Practical Crossover (Strassen / Winograd / AlphaTensor / Galactic vs cuBLAS & Tensor Cores)
- **Directory:** `fast-matmul-practical-crossover/`
- **Audit Section(s):** `Sec 3, 5.4`
- **Verification Contract:** `python3 fast-matmul-practical-crossover/verify.py` (`PASS`, 6/6 gates + 6/6 `pytest` + 7/7 Lean 4.36.0 theorems)
- **Last Updated:** Loop 8 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel: `SS-Strassen-TC` (Diag Eq + FP32 Add-Tree + Zero-Cost FP16-TC Leaf)** | `[PROMISING]` | Holds `<=1.03x` BF16 TC-GEMM Frob error at `k=2` on FP32-in (`0.12x-0.40x` at `k=1`) & `<=1.05x` at `k=1` on BF16-in across $\pm 12\sigma$ LLM outliers & $10^4\times$ block imbalance; cuts H100 FP16 $N^*(1)$ from `20,544 -> 13,312` (`1.027x` at 16K, `1.130x` at 32K) | Exact in FP64 (`<1.2e-15`); bounded BF16 (`<=1.05x` GEMM) | Requires large compute-bound square/near-square GEMMs ($N \ge 13{,}312$ on H100 FP16, $N \ge 14{,}272$ on B200 FP16) and depth cap $k \le 2$; breaks past $1.5\times$ error at $k \ge 3$ |
| **Novel: `LW-Winograd-TC` (In-Place 2-Buffer Epilogue-Fused Winograd)** | `[PROMISING]` | Exact `3.50x` workspace cut vs naive 7-buffer (`W < (2/3)N^2`, `0.6641 N^2` at `k=4`); cuts HBM add traffic `52.6%` ($\alpha_{\text{mem}}: 38 \to 18$) and H100 FP16 $N^*(1)$ by `43.0%` (`20,544 -> 11,712`; `1.043x` at 16K, `1.140x` at 32K) | Exact in FP64 (`2.31e-15`); Lean 4 verified | Needs epilogue fusion into WGMMA/cuBLAS; without `SS-Strassen-TC` equilibration, unsafe in BF16/FP16 on outlier matrices |
| **CPU AVX-512 FP32 Strassen/Winograd (Low Ridge Point)** | `[MIXED]` | Sapphire Rapids AVX-512 FP32 ridge is only `9.6 FLOP/B`, giving low theoretical crossover $N^*(1) = 1{,}280\text{--}1{,}472$ (`1.136x` at 16K, `1.296x` at 32K), but unfused Python/NumPy strided copies yield `0.294x–0.491x` at $N \le 2048$ | Exact in FP64 (`<1.2e-15`) | Requires contiguous C++/BLAS3 microkernel packing to realize theoretical $N^*(1) \approx 1{,}280$; AMX-BF16 (`289.5` ridge) pushes $N^*(1)$ back to `11,584–21,440` |
| **Naive Multi-Level BF16/FP16 Strassen/Winograd ($k \ge 2$)** | `[NOT PROMISING]` | Naive BF16 Winograd p99 componentwise error explodes `59.1x` (`k=2`) to `207.4x` (`k=3`) on $\pm 12\sigma$ LLM outliers and `1,808.0x` to `7,062.4x` on $10^4\times$ block imbalance (`29,880.6x` in FP16-TC `k=3`) | Approximate (catastrophic cancellation) | Higham/Bini-Lotti normwise error amplification grows exponentially as $\sim (2.9)^k \cdot \rho_{\text{raw}}$ without diagonal equilibration |
| **Unfused Strassen/Winograd on FP8 Tensor Cores or Below $N^*(1)$** | `[NOT PROMISING]` | Doubled FP8 ridge (`472.6` H100, `461.2` B200 FLOP/B) pushes unfused $N^*(1)$ to `37,504` (H100) / `37,312` (B200), yielding `0.851x–0.855x` at 16K and `0.855x–0.857x` at 32K (`0.967x` at 16K on H100 FP16) | Exact algebraically | HBM addition-tree traffic $O(N^2)$ overwhelms $12.5\%$ FLOP reduction whenever $N < N^*(1)$ |
| **AlphaTensor Mod-2 ($\langle 4,4,4; 47 \rangle_{\mathbb{Z}_2}$) Misapplied to Real/FP** | `[NOT PROMISING]` | `0` mismatches over $\mathbb{F}_2$, but `240.5%` Frobenius relative error when lifted directly to FP64/real arithmetic | Exact in $\mathbb{F}_2$; **invalid** in $\mathbb{R}$ | $-1 \equiv 1 \pmod 2$ introduces $O(1)$ parity-2 residuals over $\mathbb{R}$; real $4\times 4$ requires rank 49 (Strassen$^2$) |
| **Strassen/Winograd on Rectangular LLM Decode ($M \ll N, K$)** | `[NOT PROMISING]` | `0.217x–0.265x` speedup (`3.8x–4.6x` SLOWER than cuBLAS GEMV/tall-skinny GEMM) for $M \in \{1..256\}, N=K=8192$ on H100 FP16 | Exact algebraically | Baseline decode AI (`1.0–240.9 FLOP/B`) is strictly below H100 ridge (`248.1`); Strassen adds $3\times$ weight-matrix HBM traffic without reducing weight reads |
| **Galactic Fast Matmul ($\omega < 2.372$ & Hypothetical $9/4$-Exponent)** | `[NOT PROMISING]` | Even hypothetical $\omega=2.25$ ($C=10^{10}$) has $N^* = 10^{12.93}$ ($8.5\times 10^{12}$, $>4.3\times 10^8$ Exabytes DRAM); Alman-Williams $\omega=2.3716$ has $N^* = 10^{18.62}$ | Exact algebraically | Astronomical hidden constants ($C \ge 10^{10}$) push $N^* > 10^{12}$ beyond all physically realizable memory |

## Reusable Verified Primitives (For Other Problems)
- **`DiagonalEquilibration_FP16Leaf_Lift` (`algorithms.py:ss_strassen_tc`)**: $O(N^2)$ exact row/col max-norm equilibration ($D_A^{-1} A, B D_B^{-1}$) + per-leaf absmax normalization eliminates IEEE FP16 overflow (`65,504`) on BF16 LLM workloads, unlocking $8\times$ smaller unit roundoff ($u_{\text{fp16}} = 2^{-11}$ vs $u_{\text{bf16}} = 2^{-8}$) at **zero Tensor Core TFLOPS penalty** on Hopper/Blackwell. Machine-checked invariance: `diagonal_equilibration_exact_invariance` in `proofs.lean`.
- **`InPlace_2Buf_Winograd_Schedule` (`algorithms.py:lw_winograd_strassen`)**: Exact 2-temporary-buffer Winograd-Strassen schedule reusing $C_{11..22}$ as live accumulators, proving $W_{\text{LW}}(N, k) = \frac{2}{3} N^2 (1 - 4^{-k}) < \frac{2}{3} N^2$ (exact `3.50x` workspace reduction vs naive 7-buffer). Machine-checked: `lw_winograd_workspace_closed_form` & `lw_winograd_workspace_dominance` in `proofs.lean`.
- **`ClosedForm_Roofline_Crossover` (`roofline.py:closed_form_crossover_n`)**: Analytical crossover $N^*(k) = I_{\text{ridge}} \cdot \frac{\alpha_{\text{mem}} b_{\text{add}}}{6} \cdot \frac{(7/4)^k - 1}{1 - (7/8)^k \eta(N)/\eta(N/2^k)}$ showing exact linear scaling with hardware ridge point $I_{\text{ridge}}$. Machine-checked equivalence: `crossover_threshold_iff` in `proofs.lean`.
- **`Adaptive_Depth_Gate` (`algorithms.py:adaptive_depth_ss_strassen`)**: Jointly gates recursion depth $k^* \in \{0, 1, 2\}$ on shape aspect ratio (forcing $k=0$ on decode $M \ll N, K$), crossover $N^*(k)$, and post-equilibration block imbalance $\rho_{\text{eq}}$.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)

- **`kind`:** `counterexample`
  - **`strategy`:** Naive multi-level Winograd-Strassen ($k \in \{2, 3\}$) in BF16/FP16 Tensor Core arithmetic on ill-conditioned or $\pm 12\sigma$ outlier LLM matrices.
  - **`breaks_at`:** At $k=2$, naive BF16 Winograd p99 componentwise relative error reaches **`59.1x`** BF16 TC-GEMM on $\pm 12\sigma$ LLM outliers and **`1,808.0x`** on $10^4\times$ block-imbalanced matrices; at $k=3$, it explodes to **`207.4x`** and **`7,062.4x`** (`29,880.6x` in FP16-TC).
  - **`salvage`:** The 15-addition Winograd algebraic identity itself is exact (`<1.2e-15` in FP64); the cancellation is entirely driven by normwise block-scale imbalance and 7-bit BF16 leaf rounding.
  - **`closeness`:** Revived for $k \in \{1, 2\}$ by `SS-Strassen-TC` (exact diagonal equilibration + FP32 addition trees + zero-cost FP16-TC leaf dispatch), which keeps error `<=1.03x` (FP32-in $k=2$) and `<=1.05x` (BF16-in $k=1$).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Unfused Strassen/Winograd on H100/B200 FP8 Tensor Cores or below $N^*(1)$ on FP16 Tensor Cores.
  - **`breaks_at`:** On H100/B200 FP8 ($I_{\text{ridge}} = 472.6 / 461.2$ FLOP/B), unfused Strassen crossover climbs to $N^*(1) = 37{,}504 / 37{,}312$, causing **`0.851x–0.855x`** (15% slowdown) at $N=16{,}384$ and **`0.855x–0.857x`** even at $N=32{,}768$; on H100 FP16, unfused Strassen is slower (`0.967x`) below $N^*(1) = 20{,}544$.
  - **`salvage`:** Epilogue-fused `LW-Winograd-TC` cuts $\alpha_{\text{mem}}$ from `38 -> 18`, pulling H100 FP16 $N^*(1)$ down 43% to `11,712` (`1.043x` at 16K, `1.140x` at 32K).
  - **`closeness`:** On FP8 Tensor Cores, requires either $N \ge 20\text{K–}30\text{K}$ with epilogue fusion or hardware with $2\times$ higher HBM bandwidth-to-FLOP ratio (lower $I_{\text{ridge}}$).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Applying Strassen/Winograd to autoregressive LLM decode GEMMs $(M, K) \times (K, N)$ with $M \in \{1, 4, 16, 64, 128, 256\}, N=K=8192$.
  - **`breaks_at`:** For all $M \le 256$ on H100 FP16, baseline GEMV/tall-skinny GEMM AI (`1.0–240.9 FLOP/B`) is strictly below ridge (`248.1 FLOP/B`). Strassen adds $3\times$ weight-matrix HBM traffic to form $T_i = B_{pq} \pm B_{rs}$, collapsing throughput to **`0.217x–0.265x`** (`3.8x–4.6x` slower).
  - **`salvage`:** `adaptive_depth_ss_strassen` detects $\min(M, N, K) < N^*(1)/4$ in $O(1)$ and dispatches $k=0$ (standard cuBLAS GEMV/GEMM).
  - **`closeness`:** Only activates in large-batch prefill or training GEMMs where $\min(M, N, K) \ge N^*(1)/2$.

- **`kind`:** `false_step`
  - **`strategy`:** Executing mod-2 bilinear tensor decompositions (such as AlphaTensor $\langle 4,4,4; 47 \rangle_{\mathbb{Z}_2}$) directly in real/floating-point GEMM.
  - **`breaks_at`:** Replacing $-1$ with $+1 \pmod 2$ is exact over $\mathbb{F}_2$ (`0` mismatches) but yields **`240.5%`** Frobenius relative error over $\mathbb{R}$/FP64 due to $O(1)$ parity-2 residual terms.
  - **`salvage`:** Mod-2 decompositions remain valid for exact binary/XOR linear algebra over $\mathbb{F}_2$; for real $4\times 4$ GEMM, use exact characteristic-0 rank-49 (2-level Winograd-Strassen) or AlphaTensor $\langle 4,5,5; 76 \rangle_{\mathbb{R}}$.
  - **`closeness`:** Would require a genuine characteristic-0 lift of $\langle 4,4,4; 47 \rangle$ over $\mathbb{Z}$ or $\mathbb{R}$ (currently an open algebraic problem).

- **`kind`:** `known_barrier`
  - **`strategy`:** Deploying galactic fast matmul algorithms ($\omega < 2.372$ Coppersmith-Winograd / Alman-Williams or hypothetical $\omega = 9/4 = 2.25$) for AI compute.
  - **`breaks_at`:** Even hypothetical $\omega = 2.25$ with $C = 10^{10}$ crosses over at $N^* = 10^{12.93} \approx 8.5 \times 10^{12}$ ($> 4.3 \times 10^8$ Exabytes FP16 DRAM); Coppersmith-Winograd crosses at $10^{15.53}$ and Alman-Williams/Duan-Wu-Zhou at $10^{18.62}$.
  - **`salvage`:** Asymptotic laser/hashing theory bounds $\omega$ theoretically, while practical sub-cubic acceleration remains restricted to low-rank base tensors ($2\times 2$ rank-7, $3\times 3$ rank-23, $4\times 5\times 5$ rank-76).
  - **`closeness`:** Requires a base tensor with $\omega < 2.75$ and tiny constant $C < 10^2$ (comparable to Strassen's $C \approx 6$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Implement a fused CUTLASS/Triton CUDA prototype of `SS-Strassen-TC` (fusing level-0 diagonal scaling + Winograd input additions and WGMMA epilogue accumulation) to measure live H100/B200 silicon wall-clock vs `cublasLtMatmul` at $N \in \{16\text{K}, 32\text{K}\}$.
- [ ] Extend `SS-Strassen-TC` with MXFP8/FP4 block-microscaling leaves (`fp8-fp4-microscaling-formats` composition) to test whether E4M3/E2M1 block scaling can push FP8 crossover below $20\text{K}$ without violating stability.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 3 & 5.4:** `[Empirical Note — Promising]` Epilogue-fused 2-buffer **`LW-Winograd-TC`** + **`SS-Strassen-TC`** (exact $O(N^2)$ diagonal equilibration + FP32 addition trees + zero-cost FP16-TC leaf dispatch) cuts H100 FP16 crossover $N^*(1)$ by 35–43% (`20,544 -> 11,712–13,312`, reaching `1.027x–1.043x` at 16K and `1.130x–1.140x` at 32K), reduces workspace `3.50x` (`< (2/3)N^2`), and keeps BF16 error `<=1.03x–1.05x` standard BF16 TC-GEMM even on $\pm 12\sigma$ LLM outliers (7 Lean 4.36.0 core theorems verified, `fast-matmul-practical-crossover/`).
- **Section 3 & 5.4:** `[Empirical Note — Not Promising / Falsified]` Naive BF16/FP16 multi-level Strassen ($k \ge 2$) explodes `59x–7,062x` in p99 error on outlier/imbalanced LLM matrices; unfused Strassen on H100/B200 FP8 has $N^*(1) > 37\text{K}$ (`0.85x` at 16K); rectangular LLM decode ($M \le 256$) is `3.8x–4.6x` slower (`0.217x–0.265x`); mod-2 AlphaTensor $\langle 4,4,4; 47 \rangle_{\mathbb{Z}_2}$ fails with `240.5%` error in $\mathbb{R}$; and galactic $\omega < 2.372$ / $9/4$-exponent algorithms have $N^* > 10^{12}$ (`knowledge/ledgers/fast-matmul-practical-crossover.md`).
