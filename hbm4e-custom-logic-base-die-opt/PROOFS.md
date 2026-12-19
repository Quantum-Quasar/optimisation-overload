# Formal Proofs: HBM4E Custom Logic Base-Die Near-Memory Reduction & Bank Command Coalescing

All 10 theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom `axiom`)** via `/usr/bin/lean hbm4e-custom-logic-base-die-opt/proofs.lean`.

## Key Analytical Derivations

### 1. Off-Package I/O Traffic Amplification & Energy Savings
For a reduction of fan-in $R$ vectors of size $V$ bytes each:
- **Host-Pull Baseline (D1):** Transfers $R \cdot V$ input bytes out of the stack plus $V$ reduced bytes back, totaling $(R+1)V$ off-package bytes.
- **Base-Die Reduction (Alg 1 & Alg 2):** Consumes all $R \cdot V$ bytes internally over 3nm TSVs (`0.7 pJ/bit`, `4096 GB/s`) and emits only $V$ bytes off-package (`3.9 pJ/bit`, `2048 GB/s`), reducing off-package I/O by exact factor $(R+1)$ (**Theorems 2–3**).
- For any $R \ge 8$, total energy drops by $>3\times$ (**Theorem 5**); at $R = 16$, total energy drops by $>4\times$ (**Theorem 4**).

### 2. Conflict-Free Bank-Group Coalescing & Lookahead Precharge
- HBM4E exposes 32 channels $\times$ 2 pseudo-channels $\times$ 16 banks $= 1024$ independent banks (**Theorem 1**).
- XOR bank-group swizzling $\text{bg}(r, c) = (c \oplus r) \bmod 4$ maps consecutive bursts to strictly distinct bank groups (**Theorem 6**), eliminating `tCCD_L` stalls and exactly doubling CAS burst rate (**Theorem 7**).
- Over a 4-bank-group super-row (`64` bursts $\times 2\text{ ck} = 128\text{ ck}$), pipelined lookahead precharge hides $100\%$ of $t_{\text{RP}} + t_{\text{RCDRD}} = 28\text{ ck}$ (**Theorem 8**).

### 3. Thermal Guard vs. $>85^\circ\text{C}$ Refresh Cliff
- Keeping base-die junction temperature $T_j \le 85^\circ\text{C}$ preserves normal `tREFI = 3900 ck` with staggered per-bank `REFsb` (`260 / 16 = 16` exposed cycles), cutting refresh stall by $>60\times$ relative to an overheated $>85^\circ\text{C}$ stack forced into $2\times$ all-bank `REFab` (**Theorem 9**).

## Theorem Index (`proofs.lean`)
1. `hbm4e_stack_has_1024_banks` — 32 ch $\times$ 2 PC $\times$ 16 banks = 1024 banks.
2. `basedie_cuts_io_by_fanin_plus_one` — Exact $(R+1)\times$ off-package I/O reduction.
3. `basedie_io_strictly_less_than_host` — Strict I/O dominance for $R \ge 1, V > 0$.
4. `basedie_energy_beats_host_4x_at_r16` — $>4\times$ energy savings at $R=16$.
5. `basedie_energy_beats_host_3x_for_r_ge_8` — $>3\times$ energy savings for all $R \ge 8$.
6. `xor_swizzle_conflict_free` — Exhaustive `Fin 4` proof of zero consecutive BG conflicts.
7. `coalesced_swizzle_2x_cas` — Exact $2\times$ CAS throughput gain (`tCCD_S = 2` vs `tCCD_L = 4`).
8. `pipelined_superrow_hides_row_switch` — $100\%$ hiding of $t_{\text{RP}} + t_{\text{RCDRD}}$.
9. `thermal_guard_cuts_refresh_over_60x` — $>60\times$ refresh stall reduction under $\le 85^\circ\text{C}$ thermal guard.
10. `tsv_bw_doubles_offpkg_io` — Exact $2\times$ internal TSV vs off-package I/O roofline headroom.
