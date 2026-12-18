# `mechanistic-pruning-circuit-distill/`
**Structured Head/FFN/Depth Circuit Pruning & Layer-Synchronized Early-Exit vs. On-Policy GKD Pareto**

Prior lab `distill-onpolicy-logit-lab/` established On-Policy Generalized Knowledge Distillation (GKD with JSD $\beta=0.5, \lambda=0.5$). In practice, teams often prune depth (layer dropping) or width (heads/FFN channels) or add token-level early-exit to obtain fast small models — yet naive pruning severs multi-layer induction/reasoning circuits (causing sudden reasoning cliffs), unstructured sparsity fails Tensor Core hardware speedup, and naive token-level early-exit desynchronizes deeper layers' KV caches during autoregressive decoding.

This lab introduces two novel, formally proved, and empirically verified algorithms:
1. **`CircuitGuard-WidthDepth-Prune` + Post-Prune On-Policy GKD**: Protects mechanistic induction/copying/reasoning circuits via causal ablation + Block Influence (BI) + Taylor/Hessian sensitivity, jointly allocates pruning across safe depth ($\le 25\%$) and structured width (heads + FFN channels), and recovers LM distribution calibration via lightweight On-Policy GKD.
2. **`KVSync-EarlyExit`**: Eliminates autoregressive early-exit KV-cache recomputation stalls by synchronously populating skipped deeper layers' $(K^{(l)}, V^{(l)})$ entries from the shallow exit hidden state $h^{(l_e)}$ via closed-form ridge-calibrated projectors — composing **multiplicatively** with `CircuitGuard + GKD`.

---

## Headline Quantitative Results

### 1. Mechanistic Pruning & GKD Pareto (`L=8, H=4, d=40, d_ff=64`, FP64, seed=42)
| Method | Copy Acc | Reason Acc | Easy-LM KL | Structured FLOPs | HBM Ratio | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Teacher (`L=8`) | `100.0%` | `100.0%` | `0.0000` | `1.000x` (`1.00x`) | `1.000x` | Baseline |
| **`CircuitGuard-WidthDepth-Prune + GKD`** | **`100.0%`** | **`100.0%`** | **`0.0745`** | **`0.499x` (`2.00x`)** | **`0.453x`** | **`[PROMISING]`** |
| `CircuitGuard` (No Post-Prune GKD) | `100.0%` | `100.0%` | `0.2090` | `0.499x` (`2.00x`) | `0.453x` | `[NOT PROMISING]` |
| From-Scratch GKD (Equal 45-Step Budget) | `2.1%` | `4.2%` | `0.7658` | `0.499x` (`2.00x`) | `0.453x` | `[NOT PROMISING]` |
| Uniform Depth 25% (`[2, 5]`) | `100.0%` | `100.0%` | `0.1367` | `0.750x` (`1.33x`) | `0.750x` | `[MIXED]` |
| Uniform Depth 37.5% (`[1, 4, 7]`) | `0.0%` | `0.0%` | `0.4869` | `0.625x` (`1.60x`) | `0.625x` | `[NOT PROMISING]` |
| Uniform Depth 50% (`[1, 3, 5, 7]`) | `10.4%` | `10.4%` | `0.4478` | `0.500x` (`2.00x`) | `0.500x` | `[NOT PROMISING]` |
| ShortGPT BI-Only Drop 2 (`[3, 6]`) | `100.0%` | `0.0%` | `0.1066` | `0.750x` (`1.33x`) | `0.750x` | `[NOT PROMISING]` |
| Magnitude Structured Width 50% | `100.0%` | `0.0%` | `0.5683` | `0.483x` (`2.07x`) | `0.516x` | `[NOT PROMISING]` |
| Unstructured Magnitude 50% Sparsity | `100.0%` | `100.0%` | `0.0904` | `0.962` active tiles (**`0.88x` eff.**) | `1.000x` | `[NOT PROMISING]` |

### 2. Autoregressive Early-Exit KV-Sync & Multiplicative Composition
| Configuration | Mixed Reason Acc | Recomputed Layer-Tokens | Effective FLOPs vs. Dense | Total Speedup | H100 70B Roofline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense `L=8` + Naive Early-Exit (Lazy Recompute) | `100.0%` | `75` | `1.050x` | **`0.95x`** (slower) | `0.95x` |
| Dense `L=8` + Naive Early-Exit (Zero-Fill KV) | **`0.0%`** | `0` | `0.414x` | `2.42x` (broken) | — |
| **Dense `L=8` + `KVSync-EarlyExit`** | **`100.0%`** | **`0`** | **`0.561x`** | **`1.78x`** | **`1.70x`** (`1.96%` proj) |
| **`CircuitGuard + GKD + KVSync-EarlyExit`** | **`100.0%`** | **`0`** | **`0.253x`** | **`3.95x`** | **`3.40x`** |

---

## Reproduction & Verification

```bash
# 1. Machine-check all 10 pure Lean 4.36.0 core proofs (0 sorry, 0 custom axioms)
/usr/bin/lean mechanistic-pruning-circuit-distill/proofs.lean

# 2. Run full deterministic verification suite (gradient parity, pruning, KVSync, roofline, Lean)
python3 mechanistic-pruning-circuit-distill/verify.py

# 3. Run pytest unit & numerical-parity tests
pytest -q mechanistic-pruning-circuit-distill/
```

---

## Files
- `transformer_circuits.py`: Exact FP64 causal Transformer with mechanistic previous-token (`L1.H0`), induction (`L4.H0`), and relational reasoning (`L6.H1 + FFN[0..15]`) circuits.
- `pruning_algorithms.py`: `CircuitGuard-WidthDepth-Prune`, post-prune On-Policy GKD recovery, from-scratch GKD, and uniform/BI/magnitude/unstructured baselines.
- `early_exit_kvsync.py`: `KVSync-EarlyExit` closed-form ridge KV projectors and token-by-token autoregressive KV-cache simulator.
- `roofline_pareto.py`: H100-SXM5 BF16 70B GQA decode roofline & Tensor Core $16 \times 16$ dense-tile occupancy model.
- `proofs.lean` & `PROOFS.md`: 10 machine-checked Lean 4.36.0 core theorems + mathematical derivations.
- `verify.py`, `claim.json`, `tests/test_pruning_and_kvsync.py`: Deterministic verification contract and test suite.
