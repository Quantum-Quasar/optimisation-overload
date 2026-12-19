# Graveyard of Failed & Rejected Interconnect Designs (`CPO-TopoPareto`)

Each rejected design below was quantitatively evaluated in `sim.py` against the 1M-GPU pod constraints (`< 15%` interconnect power fraction, `>= 25%` bisection bandwidth fraction, `<= 8` hop diameter, `<= 128` physical switch radix) and formally bounded in `proofs.lean`.

## 1. Electrical Copper / 800G Pluggable Multi-Tier Fat-Tree (`copper_fat_tree`)
- **Failure Mode:** Interconnect power wall beyond 64K GPUs.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks at **`N = 262,144` GPUs** (transition from 3-tier to 4-tier Fat-Tree with 64-port switches).
- **Measured Failure Metrics:**
  - At `256K` GPUs: interconnect power jumps to **66.8 MW (17.5% of total pod power)**, breaching the `< 15%` power ceiling; diameter reaches `8` hops (`3.58 us` average path latency).
  - At `1M` GPUs: interconnect power hits **267.2 MW (17.5% of pod power)** — **5.34x higher** than `CPO-TopoPareto` (`50.0 MW`, `3.8%`), wasting **217.2 MW** purely in multi-tier 800G DSP pluggable transceivers (`18.0 pJ/bit` per long hop vs `5.0 pJ/bit` CPO).
- **Formal Root Cause:** Theorem `cpo_dragonfly_power_savings_over_fattree` & `dragonfly_diameter_beats_fattree` (`2 * L > 4` for all `L >= 3` tiers).

## 2. Short-Reach Electrical Copper 3D Torus (`copper_3d_torus`)
- **Failure Mode:** $O(N^{2/3})$ bisection bandwidth collapse and $O(N^{1/3})$ diameter explosion.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks immediately at **`N = 16,384` GPUs** (and formally for all $k \ge 9$, i.e., $N \ge 729$ GPUs).
- **Measured Failure Metrics:**
  - At `16K` GPUs (`k = 25`): bisection collapses to **8.0%** (violating `>= 25%` floor) and diameter is **36 hops** (violating `<= 8` hop ceiling).
  - At `1M` GPUs (`k = 102`): bisection collapses to **2.0%** (`8,224.1 Tbps` vs `209,715.2 Tbps` for `CPO-TopoPareto`, a **25.5x deficit**), diameter explodes to **153 hops** (`38.25x` worse than Dragonfly+ `4` hops), and average path latency reaches **16.37 us** (`9.35x` worse than `CPO-TopoPareto` `1.75 us`), crippling Mixture-of-Experts All-to-All collectives.
- **Formal Root Cause:** Theorems `torus_3d_diameter_monotone`, `dragonfly_diameter_beats_torus`, and `torus_bisection_collapses_vs_full` (`8 * k^2 < k^3` for all `k >= 9`).

## 3. Naive Direct All-to-All Full-Optical Rack Mesh (`naive_full_optical_mesh`)
- **Failure Mode:** Quadratic $O(R^2)$ fiber/port explosion violating both physical switch radix and CW laser static power ceilings.
- **Exact Quantitative Breakpoint (`breaks_at`):** Radix ceiling (`<= 128`) breaks at **`R = 130` racks (`N = 8,320` GPUs)**; power ceiling (`< 15%`) breaks at **`N = 262,144` GPUs**.
- **Measured Failure Metrics:**
  - At `16K` GPUs (`256` racks): requires radix **`255`** (`2x` over the 128-port physical ceiling).
  - At `1M` GPUs (`16,384` racks): requires radix **`16,383`** (`128x` over physical switch radix) and **952.0 MW (43.1% of total pod power)** in continuously biased CW lasers and optical transceivers — **19.04x higher power** than `CPO-TopoPareto`.
- **Formal Root Cause:** Theorem `full_mesh_quadratic_link_explosion` (`D * R < R * (R - 1)` for all `R > D + 1`).

## 4. Pure-CPO Intra-Rack Over-Opticization (Replacing `< 1 m` Backplane Copper with CPO)
- **Failure Mode:** Unnecessary electro-optical conversion energy penalty below the exact crossover distance `d*`.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks for every link with physical reach **`d < d* = 1.00 m`** (all intra-rack GPU-to-leaf copper backplane links at `d = 0.6 m`).
- **Measured Failure Metrics:**
  - At `d = 0.6 m`: passive copper consumes **`3.80 pJ/bit`** (`2.0 + 3.0 * 0.6`) whereas reach-independent CPO consumes **`5.00 pJ/bit`**, wasting **+31.6% intra-rack link energy** with zero reach benefit.
- **Formal Root Cause:** Theorems `cpo_energy_crossover_distance` and `hybrid_pareto_link_dominance` (`Nat.min (e0 + c * d) e_cpo` strictly dominates pure CPO below `d*` and pure copper above `d*`).
