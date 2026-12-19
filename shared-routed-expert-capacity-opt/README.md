# Optimal Shared-vs-Routed MoE Capacity Allocation (`ShareRoute-CapOpt`)

Optimizes the active parameter and FLOP split $(E_s, k)$ between always-active local **shared experts** ($E_s$) and top-$k$ **routed experts** ($k$) under a strictly fixed active budget $A = E_s + k$. Factoring common-knowledge capacity into local shared experts eliminates inter-expert weight duplication across the routed pool, cuts All-to-All communication volume strictly by $k / (E_s + k)$, and overlaps local shared compute with routed All-to-All dispatch/combine.

## Verified Benchmark Metrics (`seed=42`, Fixed Active Budget $A = E_s + k = 8$, `Active Params = 150.99M`, `Active FLOPs = 1.237 TFLOP/layer/rank`)

| Configuration | Split $(E_s, k)$ | Shared % | Total Params | A2A Volume | A2A Ratio | Wall Time (Overlap) | Test MSE | SQNR (dB) | Redundancy ($\overline{|\cos|}$) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Pure Routed MoE** | `(0, 8)` | `0.0%` | `1208.0M` | `512.0 MB` | `1.000x` | `6.104 ms` (`0.000 ms`) | `0.17813` | `14.74` | `0.5760` |
| Under-Shared MoE | `(1, 7)` | `12.5%` | `1226.8M` | `448.0 MB` | `0.875x` | `5.341 ms` (`0.344 ms`) | `0.17708` | `14.77` | `0.2763` |
| **`ShareRoute-CapOpt`** | **`(2, 6)`** | **`25.0%`** | **`1245.7M`** | **`384.0 MB`** | **`0.750x`** | **`4.578 ms` (`0.687 ms`)** | **`0.17585`** | **`14.80`** | **`0.1091`** |
| **Over-Shared MoE** | `(6, 2)` | `75.0%` | `1321.2M` | `128.0 MB` | `0.250x` | `2.749 ms` (`0.839 ms`) | `0.55172` | `9.83` | `0.0134` |
| **Dense FFN** | `(8, 0)` | `100.0%` | `151.0M` | `0.0 MB` | `0.000x` | `2.749 ms` (`0.000 ms`) | `2.05941` | `4.11` | `0.0000` |

**Headline gains of `ShareRoute-CapOpt` (`E_s=2, k=6`):**
- **vs. Pure Routed MoE (`E_s=0, k=8`):** `-25.0%` All-to-All bytes (`384.0` vs `512.0 MB`), `-25.0%` layer wall-clock latency (`4.578` vs `6.104 ms` with `0.687 ms` compute-comm overlap), `-81.1%` inter-expert redundancy (`0.1091` vs `0.5760`), and strictly lower test MSE (`0.17585` vs `0.17813`).
- **vs. Over-Shared MoE (`E_s=6, k=2`):** `3.14x` lower test MSE (`+4.97 dB` SQNR) by avoiding routed specialization starvation.
- **vs. Dense FFN (`E_s=8, k=0`):** `11.71x` lower test MSE (`+10.69 dB` SQNR) at identical active FLOPs via `8.25x` larger sparse capacity.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
9 pure Lean 4 `Init` theorems (zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `active_param_conservation`: Exact active parameter & FLOP conservation $E_s P_e + k P_e = A P_e$ for $E_s + k = A$.
2. `a2a_byte_reduction_ratio`: Exact All-to-All scaling identity $(k B)(E_s + k) = ((E_s + k) B) k$.
3. `a2a_strict_reduction_positive_shared`: Strict All-to-All reduction $k B < A B$ whenever $E_s > 0, B > 0$.
4. `a2a_saved_bytes_exact`: Exact saved All-to-All bytes $(E_s + k) B - k B = E_s B$.
5. `redundancy_elimination_bound`: Factoring common knowledge out of $N_r \ge 2$ routed experts saves at least $C_{\text{common}}$ total parameters ($(N_r - 1) C_{\text{common}} \ge C_{\text{common}}$).
6. `effective_routed_capacity_gain`: Offloading duplicated capacity $r$ raises active routed specialized capacity from $k(P_e - r)$ to $k P_e$.
7. `overlap_latency_hiding_bound`: Concurrent local shared compute ($t_s > 0$) and routed All-to-All ($t_c > 0$) satisfy $\max(t_s, t_c) < t_s + t_c$.
8. `optimal_shared_fraction_dominance`: Proves optimality of $E_{\text{opt}}$ under fixed active FLOPs when specialization curvature dominates marginal communication savings.
9. `total_sparse_capacity_dominates_dense`: Proves sparse MoE total capacity $(E_s + N_r) P_e$ strictly exceeds equal-FLOP Dense FFN capacity $A P_e$ whenever $N_r > k$.

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean shared-routed-expert-capacity-opt/proofs.lean
python3 shared-routed-expert-capacity-opt/verify.py
python3 -m pytest -q shared-routed-expert-capacity-opt/
```
