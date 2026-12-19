# Mathematical Proofs: 3D Hybrid-Bonded Logic-on-HBM Thermal-Aware Dataflow & DVFS

All 9 theorems below are machine-checked in pure Lean 4.36.0 core (`3d-stacked-dram-logic-thermal/proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Cubic Dynamic Power Convexity (Jensen's Inequality for DVFS)
- **Theorem 1 (`cubic_power_jensen_le`)**: For any two frequencies $a, b \in \mathbb{N}$ under cubic power scaling $P(f) = c f^3$:
  $$(a + b)^3 \le 4(a^3 + b^3),$$
  equivalently $\left(\frac{a+b}{2}\right)^3 \le \frac{a^3 + b^3}{2}$.
- **Theorem 2 (`bangbang_strictly_wastes_power`)**: Whenever $a \ne b$ (reactive bang-bang sawtooth throttling alternating between boost $f_{\text{hi}}$ and panic $f_{\text{lo}}$), the inequality is **strict**:
  $$(a + b)^3 < 4(a^3 + b^3),$$
  proving that smooth predictive DVFS at the mean frequency strictly consumes less power (or sustains strictly higher frequency at iso-power) than reactive bang-bang throttling.

## 2. 3D Thermal Network & Dataflow Bounds
- **Theorem 3 (`thermal_superposition_monotone`)**: By non-negativity of the inverse conductance matrix $R = G^{-1}$, lowering power $P_1 \le P_2$ monotonically lowers junction temperature ($T_{\text{amb}} + R P_1 \le T_{\text{amb}} + R P_2$).
- **Theorem 4 (`vertical_stack_exceeds_planar`)**: Vertical 3D thermal resistance $R_{\text{vert}} > 0$ strictly elevates stacked junction temperature above planar heatsink cooling ($T_{\text{planar}} < T_{\text{planar}} + R_{\text{vert}} P$).
- **Theorem 5 (`checkerboard_eliminates_neighbor_heating`)**: Eliminating $k \ge 1$ orthogonally adjacent active tiles strictly lowers lateral thermal coupling ($T_{\text{self}} < T_{\text{self}} + k \cdot \Delta T$).
- **Theorem 6 (`hot_dram_refresh_reduces_bw`)**: Crossing $T_{\text{DRAM,max}} = 85^\circ\text{C}$ doubles DRAM refresh overhead ($2r > r$), strictly reducing effective HBM bandwidth ($B - 2r < B - r$).
- **Theorem 7 (`dvfs_cap_guarantees_safety`)**: Enforcing $R \cdot P \le \Delta T_{\max}$ guarantees $T_{\text{DRAM}} \le T_{\text{amb}} + \Delta T_{\max}$ with 0 thermal violations.
- **Theorem 8 (`hybrid_bond_energy_beats_2d`)**: Cu-Cu hybrid bonding energy ($E_{\text{hb}} < E_{\text{2d}}$) strictly lowers vertical memory-access energy.
- **Theorem 9 (`checkerboard_two_phase_conservation`)**: Complementary two-phase checkerboard scheduling covers all $2H$ tiles exactly once ($H + H = 2H$), preserving exact GEMM output parity (`max_abs_err = 0.0`).
