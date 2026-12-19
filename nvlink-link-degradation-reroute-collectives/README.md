# `nvlink-link-degradation-reroute-collectives` (`DegradeRoute-Coll`)

Fault-tolerant bandwidth-weighted multi-ring/multi-tree AllReduce schedule adaptation under partial NVLink/IB lane degradation (`1–2` of `8` channels degraded to `50%` capacity) without aborting training.

## Formal Lean 4 Proof Corpus (`proofs.lean`)

**11 theorems** machine-checked in pure Lean 4 `Init` (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `uniform_ring_bottleneck_collapse` — Uniform chunking doubles completion time when any channel degrades to 50%.
2. `uniform_ring_straggler_waste` — Uniform min-link capacity `R` is strictly below fabric capacity `2*R - 1` for `R ≥ 2`.
3. `weighted_traffic_conservation` — Proportional chunking `h*(2*q) + d*q = (2*h + d)*q` conserves total message volume.
4. `maxflow_mincut_recovery_1_degraded` — `R = 8, d = 1` recovers exact `15/16` (`93.75%`) min-cut capacity (`1.875x` vs uniform `8`).
5. `maxflow_mincut_recovery_2_degraded` — `R = 8, d = 2` recovers exact `14/16` (`87.50%`) min-cut capacity (`1.750x` vs uniform `8`).
6. `weighted_beats_uniform_general` — For all `1 ≤ d < R`, weighted capacity strictly beats uniform min-link capacity.
7. `weighted_bounded_by_healthy_mincut` — Weighted capacity never exceeds healthy min-cut capacity `2*R`.
8. `naive_single_bypass_no_gain` — Shifting 1 degraded channel onto 1 healthy neighbor gives zero gain over Uniform Ring.
9. `double_bypass_collision_worse_than_uniform` — Shifting 2 degraded channels onto 1 neighbor yields `3/2` overload (worse than Uniform Ring).
10. `restart_vs_continue_crossover` — Exact trichotomy for `S * Delta` vs `T_restart`.
11. `degraderoute_reduces_cumulative_penalty` — `Delta_dr < Delta_uni` strictly lowers cumulative penalty `S * Delta_dr < S * Delta_uni`.

## Verified Metrics (`sim.py` / `verify.py`)

Workload: `M = 512 MB` AllReduce bucket, `4` buckets/step, `R = 8` parallel channels, `50%` lane degradation, `0.5%` weighted-schedule control overhead.

| Topology | Degraded `d` | Healthy (ms) | Uniform (ms) | DegradeRoute (ms) | Naive Bypass (ms) | DR Peak Eff % | Speedup vs Uniform | Restart Crossover (steps) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-GPU NVSwitch Node | 1 | 1.008 | 2.003 | **1.079** | 2.003 | **93.35%** | **1.86x** | 627,265 |
| 8-GPU NVSwitch Node | 2 | 1.008 | 2.003 | **1.156** | 2.999 | **87.19%** | **1.73x** | 304,113 |
| 512-GPU IB Pod | 1 | 2.675 | 5.230 | **2.860** | 5.230 | **93.55%** | **1.83x** | 406,372 |
| 512-GPU IB Pod | 2 | 2.675 | 5.230 | **3.055** | 7.785 | **87.56%** | **1.71x** | 197,265 |

See `graveyard.md` for 4 quantitatively verified failure modes (Uniform Ring `51.15%` straggler collapse, Naive Single-Bypass `34.36%` collision at `d = 2`, blind Abort-and-Restart `812.7x` short-horizon waste, and severe 6-rail collapse requiring restart).

## Reproduction

```bash
/home/spark/.elan/bin/lean nvlink-link-degradation-reroute-collectives/proofs.lean
python3 nvlink-link-degradation-reroute-collectives/verify.py
python3 -m pytest -q nvlink-link-degradation-reroute-collectives/test_degraderoute.py
```
