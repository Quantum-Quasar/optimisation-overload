# `inference-optimal-chinchilla-v2`: Inference-Optimal Over-Training Scaling Laws Under Quantization & MoE Sparsity

## Problem Statement

Classical Chinchilla scaling ($D/N \approx 20$) minimizes **pre-training FLOPs only**, ignoring two dominant realities of production LLM deployment:
1. **Lifetime Inference Demand ($I_{\text{inf}} \in [10^{12}, 10^{15}]$ tokens):** Serving costs (quantized weight HBM bandwidth, compute, and long-context KV-cache bandwidth scaling as $N_{\text{act}}^{2/3}$) dwarf pre-training costs by orders of magnitude.
2. **Quantization-Overtraining Degradation ($\Delta L_q = c_q (D/N_{\text{eff}})^\gamma / 2^{2b}$):** Heavily over-trained models ($D/N \ge 200\text{--}1000$) pack higher information density per parameter and suffer disproportionately severe 4-bit/3-bit/2-bit post-training quantization (PTQ) loss, creating a hard minimum feasible model size $N_{\min}(L_{\text{target}}, b)$ and flipping optimal $(N^*, D^*)$ back toward larger models or QAT/higher bitwidths.

This lab formulates joint pre-training + lifetime inference optimization (in USD, Energy kWh, and compute-equivalent FLOPs) as a **strictly convex Geometric Program (GP)** in log-space $(u, v) = (\ln N_{\text{eff}}, \ln D)$, introduces two exact algorithms, falsifies three common production dead ends, and machine-checks 9 core theorems in pure Lean 4.36.0 core (`proofs.lean`).

---

## Novel Algorithms

1. **`QuantAware-LifeOpt-Scale` (`solvers.py`)**
   - Reduces the 2D strictly convex GP to a 1D bracketed root-finding problem on the exact iso-loss lower branch $v_{\text{low}}(u)$ over $u \in (\ln N_{\min}(L_{\text{target}}, b), \infty)$.
   - Achieves global KKT optimality to `< 1e-8` (typically `< 1e-11`) in `< 1 ms` with exact USD / kWh / FLOPs unit invariance (`< 1e-10`).
   - Derives the closed-form quantization- and KV-aware balance equation:
     $$\frac{\alpha A N_{\text{eff}}^{-\alpha} + \gamma \Delta L_q}{\beta B D^{-\beta} - \gamma \Delta L_q} = 1 + \frac{C_{\text{inf,w}} + \psi C_{\text{inf,kv}}}{C_{\text{train}}}.$$

2. **`Pareto-Regime-Router` (`solvers.py`)**
   - Jointly optimizes `(N*, D*, bitwidth b*, mode PTQ/QAT, MoE active ratio rho*)` under HBM GPU-capacity limits and coupon-collector MoE batch weight-read amplification $M_{\text{cc}}(\rho, B_{\text{dec}}) = (1 - (1-\rho)^{B_{\text{dec}}}) / \rho$.
   - Computes exact crossover boundaries ($I^*_{4\text{v}8}$ where 4-bit over-training beats 8-bit Chinchilla, PTQ $\to$ QAT reversal, and MoE mid-batch coupon-collector trough).

---

## Headline Quantitative Results (`L_target = 1.95` nats, H100-SXM5 80GB Roofline)

### 1. Lifetime Cost vs. Classical Chinchilla (`B_dec = 32`, `S_ctx = 4096`)
| Lifetime Demand $I_{\text{inf}}$ | Chinchilla 8b ($D/N=20$) | LifeOpt 4b PTQ | LifeOpt 4b QAT | Best Dense (`Pareto-Router`) | Best MoE (`Pareto-Router`) | Chinchilla Waste (vs Dense / MoE) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $10^{12}$ tokens | \$1.79M | \$1.62M | \$1.15M | \$1.00M (`b=8, PTQ`) | \$0.46M (`b=6, QAT, rho=0.125`) | **1.79× / 3.92×** |
| $10^{13}$ tokens | \$11.39M | \$6.40M | \$3.79M | \$2.96M (`b=6, QAT`) | \$1.92M (`b=6, QAT, rho=0.125`) | **3.85× / 5.92×** |
| $10^{14}$ tokens | \$107.40M | \$49.46M | \$25.28M | \$15.92M (`b=6, QAT`) | \$12.82M (`b=6, QAT, rho=0.125`) | **6.75× / 8.38×** |
| $10^{15}$ tokens | \$1,067.44M | \$475.79M | \$232.45M | \$112.83M (`b=8, QAT`) | \$101.44M (`b=8, QAT, rho=0.25`) | **9.46× / 10.52×** |

### 2. Quantization-Overtraining Reversal at $I_{\text{inf}} = 10^{15}$ (PTQ, Dense)
As bitwidth drops under PTQ, quantization degradation forces optimal $N^*$ **upward** by orders of magnitude:
- `b=16`: $N^* = 3.72\text{B}$ (\$141.4M) $\to$ `b=8`: $N^* = 4.39\text{B}$ (\$118.9M) $\to$ `b=6`: $N^* = 7.97\text{B}$ (\$166.5M) $\to$ `b=4`: **$N^* = 31.18\text{B}$** ($7.11\times$ larger than 8-bit, \$475.8M) $\to$ `b=3`: $N^* = 92.66\text{B}$ (\$1.17B) $\to$ `b=2`: $N^* = 373.46\text{B}$ (\$3.99B).
- Exact demand crossover where 4-bit over-training beats 8-bit Chinchilla: $I^*_{4\text{v}8} = 5.88 \times 10^{11}$ tokens (PTQ) and $2.79 \times 10^9$ tokens (QAT).

### 3. Falsified Dead Ends
- **Dead End 1 (`chinchilla_dn20_prod_serving`):** Wastes **6.75×–9.46×** (dense) and **8.38×–10.52×** (MoE) lifetime USD and Energy (kWh) at $10^{14}\text{--}10^{15}$ tokens.
- **Dead End 2 (`extreme_overtrain_lowbit_ptq`):** At $D/N = 1{,}200$ on a fixed 4.0 GB weight budget, 2-bit PTQ (16B) collapses to **4.101 nats** ($\Delta L_q = +2.195$) and 3-bit PTQ (10.67B) degrades to **2.485 nats** ($\Delta L_q = +0.549$), losing decisively to a same-byte 4-bit model (8B, $D/N = 300$, **2.061 nats**, $8\times$ fewer training FLOPs). At iso-loss $L = 1.95$ ($I_{\text{inf}} = 10^{14}$), 2-bit and 3-bit PTQ cost **8.21×** and **2.42×** more than 4-bit PTQ.
- **Dead End 3 (`kv_cache_blind_sizing`):** At 128K context ($b = 8, I_{\text{inf}} = 10^{13}$), ignoring KV-cache (81.9% of true cost) oversizes $N^*$ by **1.74×** (9.20B vs 5.29B), underestimates lifetime cost by **13.0×**, and wastes **+28.3%** excess lifetime dollars.

---

## Exact Reproduction Commands

```bash
/usr/bin/lean inference-optimal-chinchilla-v2/proofs.lean
python3 inference-optimal-chinchilla-v2/verify.py
pytest -q inference-optimal-chinchilla-v2/
```
