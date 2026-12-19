# `CPO-TopoPareto`: Co-Packaged Optics vs Electrical Copper Topology Pareto for 1M-GPU Pods

## Technical Overview

Scaling AI superpods from 16K to 1M GPUs (`800 Gbps/GPU` unidirectional scale-out, `1.2 kW/GPU` TDP) exposes a three-way interconnect trilemma:
- **Multi-tier Copper/Pluggable Fat-Trees** preserve 100% bisection but hit a **power wall** (`17.5%` of total pod power, `267.2 MW` at 1M GPUs) due to multi-hop `18 pJ/bit` 800G DSP pluggable optics.
- **Short-reach Copper 3D Tori** stay low-power (`3.3%`) but suffer $O(N^{2/3})$ **bisection collapse** (`2.0%` at 1M GPUs) and $O(N^{1/3})$ **hop-count explosion** (`153` hops, `16.37 us` latency).
- **Full-Optical Rack Meshes** achieve 1-hop diameter but suffer $O(R^2)$ **radix and static-laser explosion** (`16,383` ports/rack, `952.0 MW` / `43.1%` pod power at 1M GPUs).

**`CPO-TopoPareto`** solves the Pareto frontier via a hybrid link-and-topology co-design:
1. **Exact Crossover Link Policy (`d* = 1.00 m`):** Use passive copper (`2.0 + 3.0 d` pJ/bit -> `3.80 pJ/bit` at `0.6 m`) strictly below `d*` for intra-rack NVLink/leaf backplanes, and reach-independent Co-Packaged Optics (`5.0 pJ/bit`) for all inter-rack links (`d > d*`).
2. **CPO Dragonfly+ Fabric:** Constant **4-hop diameter**, **50% global non-blocking bisection**, feasible **`<= 128`-port switch radix**, and **`3.8%` interconnect power fraction** (`50.0 MW`) at 1M GPUs.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)

10 machine-checked theorems in pure Lean 4 core (`Init` only — zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `torus_3d_diameter_monotone` | 3D Torus diameter `3 * (k / 2)` strictly grows as side length `k` increases by `>= 2` |
| 2 | `dragonfly_diameter_beats_torus` | Dragonfly+ diameter `4` is strictly less than 3D Torus diameter for all `k >= 4` |
| 3 | `dragonfly_diameter_beats_fattree` | Dragonfly+ diameter `4` strictly beats `L`-tier Fat-Tree diameter `2 * L` for all `L >= 3` |
| 4 | `torus_bisection_collapses_vs_full` | 3D Torus bisection `2 * k^2` falls strictly below 25% of full bisection (`8 * k^2 < k^3`) for `k >= 9` |
| 5 | `dragonfly_bisection_dominates_torus` | 50%-bisection Dragonfly+ strictly dominates 3D Torus bisection (`4 * (2 * k^2) < k^3`) for `k >= 9` |
| 6 | `cpo_energy_crossover_distance` | Exact crossover `d*`: copper strictly wins for `d < d*`, CPO strictly wins for `d > d*` |
| 7 | `hybrid_pareto_link_dominance` | `Nat.min (e0 + c * d) e_cpo` dominates both pure copper and pure CPO across all reaches |
| 8 | `pod_interconnect_power_ceiling` | `85 * P_net < 15 * P_gpu` guarantees `< 15%` pod interconnect power for every `N >= 1` |
| 9 | `full_mesh_quadratic_link_explosion` | All-to-all mesh links `R * (R - 1)` strictly exceed any `D`-radix fabric `D * R` for `R > D + 1` |
| 10 | `cpo_dragonfly_power_savings_over_fattree` | Strict `> 2x` total network energy reduction over pluggable Fat-Tree for all traffic `V >= 1` |

## Verified Metrics Table (16K–1M GPUs)

Exact crossover distance: **`d* = 1.00 m`** (`e_cu(0.6 m) = 3.80 pJ/bit`, `e_cpo = 5.00 pJ/bit`, `e_plug = 18.00 pJ/bit`).

| Pod Scale | Topology | Diameter (hops) | Bisection (% / Tbps) | Net Power (MW / % Pod) | Switch Radix | Avg Latency | Pareto Feasible |
|---|---|---:|---:|---:|---:|---:|:---:|
| **16K** | `copper_fat_tree` | 6 | 100.0% (6,553.6) | 2.9 MW (13.0%) | 64 | 1.94 us | PASS |
| **16K** | `copper_3d_torus` | 36 | 8.0% (524.3) | 0.7 MW (3.3%) | 6 | 4.01 us | FAIL |
| **16K** | `naive_full_optical_mesh` | 1 | 100.0% (6,553.6) | 0.4 MW (2.1%) | 255 | 0.42 us | FAIL |
| **16K** | **`cpo_topopareto`** | **4** | **50.0% (3,276.8)** | **0.7 MW (3.6%)** | **64** | **1.12 us** | **PASS** |
| **64K** | `copper_fat_tree` | 6 | 100.0% (26,214.4) | 11.8 MW (13.0%) | 64 | 2.14 us | PASS |
| **64K** | `copper_3d_torus` | 60 | 5.0% (1,310.7) | 2.7 MW (3.3%) | 6 | 6.42 us | FAIL |
| **64K** | `naive_full_optical_mesh` | 1 | 100.0% (26,214.4) | 4.5 MW (5.4%) | 1,023 | 0.52 us | FAIL |
| **64K** | **`cpo_topopareto`** | **4** | **50.0% (13,107.2)** | **2.9 MW (3.6%)** | **64** | **1.21 us** | **PASS** |
| **256K** | `copper_fat_tree` | 8 | 100.0% (104,857.6) | 66.8 MW (17.5%) | 64 | 3.58 us | FAIL |
| **256K** | `copper_3d_torus` | 96 | 3.1% (3,276.8) | 10.9 MW (3.3%) | 6 | 10.27 us | FAIL |
| **256K** | `naive_full_optical_mesh` | 1 | 100.0% (104,857.6) | 61.9 MW (16.4%) | 4,095 | 0.72 us | FAIL |
| **256K** | **`cpo_topopareto`** | **4** | **50.0% (52,428.8)** | **11.6 MW (3.6%)** | **64** | **1.39 us** | **PASS** |
| **1M** | `copper_fat_tree` | 8 | 100.0% (419,430.4) | 267.2 MW (17.5%) | 64 | 4.78 us | FAIL |
| **1M** | `copper_3d_torus` | 153 | 2.0% (8,224.1) | 43.5 MW (3.3%) | 6 | 16.37 us | FAIL |
| **1M** | `naive_full_optical_mesh` | 1 | 100.0% (419,430.4) | 952.0 MW (43.1%) | 16,383 | 1.12 us | FAIL |
| **1M** | **`cpo_topopareto`** | **4** | **50.0% (209,715.2)** | **50.0 MW (3.8%)** | **128** | **1.75 us** | **PASS** |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/optical-wafer-interconnect-topology-opt
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
