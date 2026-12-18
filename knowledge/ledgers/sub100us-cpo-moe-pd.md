# Ledger: Sub-100µs Co-Packaged Optics (CPO) & Fast-OCS for Token-Level MoE All-to-All & Layer-Wise Disaggregated PD KV Transfers
- **Directory:** `sub100us-cpo-moe-pd/`
- **Audit Section(s):** Wave 25 — 2028+ Frontier #1 (Sub-100µs CPO & Fast-OCS Fabrics)
- **Verification Contract:** `python3 sub100us-cpo-moe-pd/verify.py` (`PASS`) + `/usr/bin/lean sub100us-cpo-moe-pd/proofs.lean` (`PASS`, 11 theorems, 0 sorry, 0 custom axioms) + `pytest -q sub100us-cpo-moe-pd/` (`PASS`)
- **Last Updated:** Wave 25 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SlotSync-CPO-MoE`** (Demand-Aware BvN / Quantized-Slot Fast-OCS + Guard-Band Amortization) | `[PROMISING]` | `0.0%` optical drops; `90.9%–98.0%` goodput (`10–50 us` slots); `175–176 us` MoE A2A makespan across 1K–64K GPUs (**2.21×–2.49×** vs 800G IB Clos, **57.7×–58.1×** vs 10ms MEMS, **12.14×** goodput vs OBS, **17.1×–220.0×** vs Uniform TDMA); **7.88×–14.13×** lower energy (`4.0` vs `31.5–56.5 pJ/bit`); `0` electrical spine switches | Exact FP64 analytical parity (`<1e-12`); exact 0-collision BvN decomposition (`<=1e-6` MB); Lean 4 proved | Requires global sub-µs clock sync (`t_g <= 1.0 us`) and microbatch/layer-tile aggregation (`t_slot >= 10 us`) |
| **`OptiPipe-PD`** (Direct Fast-OCS Circuit Layer-Wise Disaggregated PD KV Pipeline) | `[PROMISING]` | Hides all `L-1 = 63` layers behind prefill compute (8K–128K context); 32K exposed KV stall = **81.0 us** (1.6T CPO) / **41.0 us** (3.2T CPO) vs `5,121.0 us` Bulk CPO (**63.2×**), `12,806.0 us` 800G IB Clos (**158.1×**), and `15,120.0 us` 10ms MEMS (**186.7×**); **14.13×** lower KV transfer energy | Exact FP64 analytical parity (`<1e-12`); Lean 4 proved | Breaks when `t_comp < t_kv` (e.g., high prefix-cache hit migrating 32K KV with tiny compute: `47.67×` stall rise at `t_comp = 20 us`) |
| **F1: Per-Token `<1 µs` Fast-OCS Switching** | `[NOT PROMISING]` | Guard-band overhead `t_g / (t_g + t_slot)` hits `83.3%` (`0.2 us`), `66.7%` (`0.5 us`), `55.6%` (`0.8 us`) (`>50%`), collapsing goodput to `16.7%–44.4%` | Exact FP64 + Lean 4 Theorem 2 | Guard-band dominates whenever `t_slot < t_g` |
| **F2: Unsynchronized Contention-Prone Fast-OCS (OBS)** | `[NOT PROMISING]` | `58.01%` Monte Carlo drops (`58.24%` analytical; `46.9%–74.0%` across 1K–64K GPUs at `alpha=1.2, rho=0.70`), collapsing effective goodput to `7.85%` (`12.14×` worse than `SlotSync-CPO-MoE`) and p99 latency to `320.0 us` vs `21.0 us` | MC parity `<1.0 pp` vs closed-form Poisson model | Bufferless optical core drops all simultaneous `k >= 2` destination collisions |
| **F3: Skew-Blind Uniform Round-Robin TDMA Under Zipfian MoE Skew** | `[NOT PROMISING]` | Wastes `88.8%` (`alpha=0.8`), `94.6%` (`alpha=1.2`), `96.3%` (`alpha=1.5`) of optical slots (`>80%`), inflating makespan `17.14×` at `P=64` (`3,017.5` vs `176.0 us`) and `220.0×` at 64K GPUs (`38,724.6` vs `176.0 us`) | Exact FP64 + Lean 4 Theorem 6 | Fixed uniform slot sizing must provision for `W_max` on every pair |
| **F4: 3-Tier Electrical Clos Spine Scaling (800G IB)** | `[NOT PROMISING]` | Fabric energy reaches `56.5 pJ/bit` (`>30 pJ/bit`, `14.13×` worse than CPO `4.0 pJ/bit`), `5.92 MW` full-bisection at 64K GPUs (vs `0.42 MW` CPO), and `5,120` 51.2T electrical switches (vs `0` electrical spine switches) | Exact FP64 + Lean 4 Theorems 7–8 | 5 switch ASIC hops + 4 pluggable OEO conversions create an irreducible electrical energy wall |

## Reusable Verified Primitives (For Other Problems)
- **`guard_band_efficiency_lower_bound` & `sub1us_guard_band_overhead_exceeds_half`** (`sub100us-cpo-moe-pd/proofs.lean`, Theorems 1–3): Exact `Nat` bounds proving `t_slot >= k * t_g => eta >= k / (k + 1)` and `t_slot < t_g => overhead > 50%`. Reusable by any TDMA/OCS fabric or optical-interconnect scheduling lab.
- **`birkhoff_slot_schedule` & `birkhoff_matching_contention_freedom`** (`sub100us-cpo-moe-pd/simulator.py`, `proofs.lean` Theorems 4–5): Exact augmenting-path Birkhoff-von Neumann doubly-stochastic padding + permutation decomposition guaranteeing 0 bufferless optical collisions and exact `R_max` conservation.
- **`optipipe_pd_layerwise_hiding`** (`sub100us-cpo-moe-pd/proofs.lean`, Theorems 9–10): Formal layer-wise optical KV pipeline hiding bound (`t_kv <= t_comp => exposed = t_g + t_kv`, saving `(L - 1) * t_kv`). Directly composes with disaggregated PD routing (`disaggregated-pd-routing/`).
- **`cpo_vs_electrical_3tier_energy_dominance`** (`sub100us-cpo-moe-pd/proofs.lean`, Theorems 7–8): Exact `14×` CPO vs 3-tier electrical Clos energy dominance certificate (`4.0` vs `56.5 pJ/bit`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Per-token `<1 µs` fast-OCS circuit switching (`t_slot in {0.2, 0.5, 0.8} us`) attempting fine-grained single-token routing over silicon-photonic MZI switches (`t_g = 1.0 us`).
  - **`breaks_at`:** `t_slot < t_g` (`t_slot < 1.0 us` at nominal SiPh guard band): guard-band overhead `t_g / (t_g + t_slot)` exceeds `50%` (`55.6%–83.3%`), collapsing goodput to `16.7%–44.4%` (Lean 4 Theorem 2).
  - **`salvage`:** Sub-100µs switching itself is viable when amortized over `10–50 us` microbatch/layer-tile slots (`90.9%–98.0%` goodput).
  - **`closeness`:** Revivable for `0.5 us` slots only if electro-optic switching + cluster-wide clock skew + fiber-length compensation drop total `t_g <= 0.05 us` (`50 ns`).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Unsynchronized contention-prone fast-OCS (Optical Burst Switching, OBS) relying on RDMA retransmissions instead of global slot synchronization and Birkhoff matching.
  - **`breaks_at`:** Bufferless optical core under Zipfian MoE traffic (`alpha = 1.2, rho = 0.70`): simultaneous destination collisions cause `58.01%` Monte Carlo drops (`46.9%–74.0%` across 1K–64K GPUs, `>30%`), triggering `150 us` Go-Back-N RTO storms that collapse goodput to `7.85%` and inflate p99 latency `15.2×` (`320.0` vs `21.0 us`).
  - **`salvage`:** Analytical Poisson collision formula `1 - (1/(P*rho)) * sum(1 - exp(-P*rho*p_j))` accurately predicts OBS collapse within `<1.0 pp` of discrete-event simulation.
  - **`closeness`:** Only viable at ultra-low offered load (`rho < 0.05`) or with high-radix optical deflection/electrical edge buffering (which re-introduces OEO energy).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Skew-blind uniform round-robin TDMA optical slot schedule allocating equal slot duration across all `P - 1` pod pairs without adapting to Zipfian MoE expert skew.
  - **`breaks_at`:** `alpha >= 0.8` (`5 * S <= P * W_max`, Lean 4 Theorem 6): wastes `88.8%` (`alpha=0.8`), `94.6%` (`alpha=1.2`), and `96.3%` (`alpha=1.5`) of optical slot capacity (`>80%`), inflating makespan `17.14×` at `P=64` and `220.0×` at 64K GPUs vs `SlotSync-CPO-MoE`.
  - **`salvage`:** Uniform TDMA remains optimal (`100%` slot utilization) strictly for uniform all-to-all traffic (`alpha = 0.0`) with zero skew.
  - **`closeness`:** Revivable only if MoE routing is forced to uniform load balance (`alpha -> 0.0`) via strict capacity-factor dropping (which degrades model quality).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Scaling 3-tier electrical Clos fat-tree spine switches (800G IB / pluggable optics) to 4K–64K GPUs.
  - **`breaks_at`:** `N_GPU > 1,024` (transition from 2-tier to 3-tier Clos): 5 switch ASIC hops + 4 pluggable OEO conversions drive fabric energy to `56.5 pJ/bit` (`>30 pJ/bit`, `14.13×` worse than CPO `4.0 pJ/bit`), `5.92 MW` full-bisection power, and `5,120` 51.2T electrical switches at 64K GPUs.
  - **`salvage`:** Electrical packet switching remains useful inside 64-GPU copper NVLink scale-up pods (`<2 m` reach).
  - **`closeness`:** Requires eliminating OEO conversions and multi-tier spine ASICs via direct CPO + Fast-OCS.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `SlotSync-CPO-MoE` to joint multi-plane optical striping (`P_planes = 4`) for combined sub-100µs switching + fault-tolerant 0-restart optical failover (composing with `photonic-optical-interconnect-sim/` FaultGuard-OCS).
- [ ] Evaluate hybrid `OptiPipe-PD` + prefix-cache-aware KV compression (FP8/INT4 KV) to restore `t_kv <= t_comp` hiding in the prefix-cache migration regime (`breaks_at` boundary).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 25 — 2028+ Frontier #1:** `[Empirical Note — Promising]` `SlotSync-CPO-MoE` (demand-aware Birkhoff-von Neumann / quantized-slot fast-OCS scheduler with `10–50 us` guard-band amortization) and `OptiPipe-PD` (direct sub-100µs optical circuit layer-wise KV pipeline) completely eliminate electrical spine switches across 1K–64K GPUs (`4.0` vs `56.5 pJ/bit`, `14.13×` energy reduction, `0` vs `5,120` electrical switches), delivering `0.0%` optical drops, `2.21×–2.49×` faster MoE All-to-All vs 800G IB Clos (`57.7×–58.1×` vs 10ms MEMS-OCS), and `63.2×–186.7×` lower exposed PD KV transfer stall at 32K context (`81.0 us` @ 1.6T CPO, `41.0 us` @ 3.2T CPO).
- **Wave 25 — 2028+ Frontier #1:** `[Empirical Note — Not Promising / Falsified]` Falsified four sub-100µs optical scaling dead ends: (F1) per-token `<1 us` switching (`55.6%–83.3%` guard-band overhead `>50%`), (F2) unsynchronized bufferless OBS (`46.9%–74.0%` burst drops, `7.85%` goodput), (F3) skew-blind uniform TDMA under Zipfian MoE skew (`88.8%–96.3%` wasted optical slots, `17.1×–220.0×` slower), and (F4) 3-tier electrical Clos spine scaling (`56.5 pJ/bit` vs CPO `4.0 pJ/bit`).
