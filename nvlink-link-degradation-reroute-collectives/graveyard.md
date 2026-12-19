# Graveyard: Failed & Rejected Designs for Degraded-Link Collective Re-Routing

All failure modes below are quantitatively verified in `sim.py` (`probe_graveyard_failures()`) and checked by `verify.py` / `test_degraderoute.py`.

---

## G1: Standard Uniform-Chunk Ring AllReduce Under Single-Lane Degradation
- **Kind:** `known_barrier`
- **Strategy:** Keep static uniform `M / R` chunk splitting across all `R = 8` parallel rings/rails when 1 lane degrades to `50%` capacity.
- **Breaks at:** `d = 1` degraded lane (`50%` BW). Barrier synchronization throttles all 7 healthy lanes to the slowest lane's rate, collapsing collective efficiency to **`51.15%`** on the 512-GPU IB pod (`5.230 ms` vs `2.675 ms` healthy) and **`50.32%`** on the 8-GPU NVSwitch node (`2.003 ms` vs `1.008 ms`) despite `93.75%` of aggregate fabric bandwidth remaining healthy (`uniform_ring_straggler_waste`). `DegradeRoute-Coll` beats Uniform Ring by **`1.83x–1.86x`**.
- **Salvage:** Uniform chunking is optimal only when all `R` channels are strictly symmetric (`d = 0`).

## G2: Naive Single-Bypass Rerouting (Dumping Degraded Load onto One Neighbor)
- **Kind:** `false_step`
- **Strategy:** Disable degraded channel(s) and shift their entire `1/R` chunk(s) onto a single adjacent healthy channel to avoid global weight recomputation.
- **Breaks at:** `d = 1` gives **zero gain** over Uniform Ring (`51.15%` eff, `5.230 ms`, proved in `naive_single_bypass_no_gain`) because the neighbor carries `2/R` at `1.0x` rate; at `d = 2` on the same neighbor, the neighbor carries `3/R`, collapsing efficiency to **`34.36%`** (`7.785 ms`) — **strictly worse than Uniform Ring** and **`2.55x` slower than `DegradeRoute-Coll`** (`double_bypass_collision_worse_than_uniform`).
- **Salvage:** Traffic shedding must be proportionally distributed across *all* remaining healthy channels (`f_i = BW_i / sum BW_j`).

## G3: Blind Immediate Abort-and-Restart on Any Single-Lane Degradation
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Trigger immediate job abort, spare-node swap, and checkpoint reload (`T_restart = 300 s`) as soon as telemetry detects 1 degraded IB rail (`50%` BW).
- **Breaks at:** Short-to-medium remaining horizons before a planned checkpoint or job completion (e.g., `S = 500` remaining steps on the 512-GPU IB pod). Continuing with `DegradeRoute-Coll` incurs only **`0.37 s`** total cumulative step penalty across 500 steps vs **`300.0 s`** abort-and-restart downtime — an **`812.7x` time waste**! Exact crossover for `DegradeRoute-Coll` does not occur until **`406,372` steps** (`restart_vs_continue_crossover`).
- **Salvage:** Gate job restarts on the exact crossover criterion `S_remaining * Delta_step > T_restart`.

## G4: Always-Continue Policy Under Severe Multi-Rail Fabric Collapse
- **Kind:** `regime_inversion`
- **Strategy:** Never abort training even when a majority of IB rails collapse severely (`6 of 8` rails degraded to `10%` capacity).
- **Breaks at:** `d = 6`, `degrade_ratio = 0.1` on the 512-GPU IB pod. Even optimal max-flow min-cut `DegradeRoute-Coll` can only recover **`33.35%`** of healthy throughput, shrinking the abort-and-restart crossover down to **`14,028` steps** — well below a `50,000`-step multi-day training leg, where continuing loses `> 1,069 s` vs a `300 s` restart.
- **Salvage:** Pair `DegradeRoute-Coll` with a live crossover monitor that continues seamlessly under mild degradation (`d = 1..2` at `50%`) and triggers a clean checkpoint-and-swap only when `S_remaining > T_restart / Delta_dr`.
