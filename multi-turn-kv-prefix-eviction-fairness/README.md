# FairPin-MultiTurnKV: Multi-Turn Agentic KV Prefix Pinning & Fair-Share Eviction (Wave 32)

Balances multi-turn agentic KV prefix reuse against multi-tenant fairness in a shared HBM KV cache (`C = 1024` blocks, `8` heterogeneous tenants). `FairPin-MultiTurnKV` combines:
1. **Per-tenant protected fair-share floor** (`F = floor(C / K) = 128` blocks) where active multi-turn prefixes can be pinned without ever risking HBM OOM (`sum(pins) <= K * F <= C`).
2. **Work-conserving elastic borrowing** allowing active tenants with working sets `> F` to opportunistically use idle tenants' slack in the unpinned tier.
3. **Max-over-share weighted-LRU reclamation** guaranteeing that any below-floor tenant can always reclaim a block from an over-share tenant (`u_j > F`), formally proved via pigeonhole induction in Lean 4.

---

## Verified Benchmark Metrics (`sim.py` / `verify.py`, `C=1024` blocks, `8` tenants, `240` steps)

| Policy | OOM Rejects | Overall Hit | Interactive Hit | Elastic Hit | Jain Fairness (HR) | Avg TTFT | Interactive p95 TTFT | Avg HBM Util |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `global_lru` | 0 | 83.9% | 59.4% | 80.4% | 0.968 | 39.1 ms | 64.2 ms | 99.3% |
| `unbounded_pin` | **488** | 2.4% | 0.8% | 1.2% | 0.275 | 332.2 ms | 304.0 ms | 99.3% |
| `static_partition` | 0 | 52.3% | 84.9% | 71.1% | 0.927 | 63.3 ms | 57.0 ms | 68.1% |
| **`fairpin`** | **0** | **72.8%** | **84.9%** | **88.1%** | **0.982** | **47.6 ms** | **57.0 ms** | **99.3%** |

- **vs `Global-LRU`:** **`+25.5 pp`** higher interactive prefix hit rate (`84.9%` vs `59.4%`, zero cross-tenant prefix thrashing), **`1.13×`** lower interactive p95 TTFT (`57.0 ms` vs `64.2 ms`), higher Jain Fairness (`0.982` vs `0.968`).
- **vs `Static-Partition`:** **`+31.2 pp`** higher HBM utilization (`99.3%` vs `68.1%`), **`+17.0 pp`** higher elastic hit rate (`88.1%` vs `71.1%`), **`+20.5 pp`** higher overall hit rate (`72.8%` vs `52.3%`), **`1.33×`** lower average TTFT (`47.6 ms` vs `63.3 ms`).
- **vs `Unbounded-Pin`:** Eliminates all **`488`** OOM rejections (`0` vs `488`), **`6.98×`** lower average TTFT (`47.6 ms` vs `332.2 ms`), **`3.57×`** higher Jain Fairness (`0.982` vs `0.275`).

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 (`Init`-only; **0 `sorry`**, **0 `import Mathlib`**, **0 custom `axiom`s**; **17 `theorem` declarations** = 11 main theorems + 6 helper lemmas):

1. `total_hbm_capacity_invariant` — Exact occupancy preservation `U' <= C` across admit and evict-then-admit transitions.
2. `pin_budget_sum_le` & `pin_budget_no_oom` — Per-tenant pin cap `p_i <= F` with `K * F <= C` guarantees `sumList pins <= C` (zero pin OOM).
3. `pigeonhole_reclaimable_excess` — List induction proof that when `sum(u) >= K * F` and any `u_i < F`, there exists a victim `u_j > F`.
4. `per_tenant_min_guarantee` — Cross-tenant fair-share eviction never drops any tenant below floor `F`.
5. `work_conserving_beats_static` — Idle slack `F - u_idle > 0` lets an active tenant with `W > F` hold strictly more than static cap `F`.
6. `jain_fairness_bounded_one` — General `List Nat` Cauchy-Schwarz proof `(sum x)^2 <= n * sum(x^2)` (`J(x) <= 1`).
7. `jain_fairness_lower_bound` — Exact `List Nat` lower bound `(m^2) * (n * sum(x^2)) <= (M^2) * (sum x)^2` (`J(x) >= (m / M)^2`).
8. `jain_perfect_equality` — Exact `J = 1` for equal shares `List.replicate n s`.
9. `thrashing_free_working_set` — Working set `W <= F` retains 100% residency across arbitrary `T` external bursts.
10. `unbounded_pin_starvation` — Unbounded hog pinning `P_hog >= C` forces `C - P_hog < r` OOM starvation.

---

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
