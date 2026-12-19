# Graveyard: Rejected & Failed Multi-Tenant KV Cache Policies

All failure modes below are deterministically verified by `sim.py` and `verify.py` on the 8-tenant, `C = 1024`-block HBM benchmark (`240` steps, `520` total turns across 2 hog agents, 4 interactive multi-turn agents, and 2 intermittently active elastic agents).

---

## 1. `Unbounded-Pin` (Session-Lifetime KV Pinning Without Per-Tenant Cap)
- **Design:** Pin every active multi-turn session's KV prefix blocks until `is_session_end`, with no per-tenant pin budget.
- **Failure Mode:** Heavy hog sessions (`200–256` blocks each) lock up 100% of the `1024`-block HBM pool (`unbounded_pin_starvation` in `proofs.lean`), leaving zero evictable slots for arriving turns.
- **Quantitative Breakdown (`sim.py`):**
  - **488 OOM admission rejections** (out of `520` turns = `93.8%` rejection/starvation rate).
  - Overall prefix hit rate collapses to **`2.4%`** (interactive: **`0.8%`**, elastic: **`1.2%`**).
  - Jain Fairness Index on hit rate collapses to **`0.275`**.
  - Average TTFT explodes to **`332.2 ms`** (`6.98×` worse than `FairPin-MultiTurnKV`'s `47.6 ms`); interactive p95 TTFT hits **`304.0 ms`**.

## 2. `Global-LRU` (Single Unpartitioned Global LRU Pool)
- **Design:** Evict the globally least-recently-used KV block across all tenants whenever HBM is full.
- **Failure Mode:** Bursty hog agents firing back-to-back tool calls refresh their own `260`-block working sets every step, sweeping out the warm `96–120`-block prefixes of interactive tenants during their think-time gaps (noisy-neighbor cache monopolization & prefix thrashing).
- **Quantitative Breakdown (`sim.py`):**
  - Interactive prefix hit rate drops to **`59.4%`** (**`-25.5 percentage points`** below `FairPin-MultiTurnKV`'s **`84.9%`**).
  - Interactive p95 TTFT degrades to **`64.2 ms`** (vs **`57.0 ms`** under `FairPin-MultiTurnKV`).
  - Elastic tenant hit rate drops to **`80.4%`** (vs **`88.1%`** under `FairPin-MultiTurnKV`), pulling Jain Fairness down to **`0.968`** (vs **`0.982`**).

## 3. `Static-Partition` (Strict Equal `C / K = 128`-Block Slices Per Tenant)
- **Design:** Hard-partition the `1024`-block HBM pool into `8` isolated `128`-block slices (`1` per tenant) with zero cross-tenant borrowing.
- **Failure Mode:** Non-work-conserving isolation (`work_conserving_beats_static` in `proofs.lean`). Idle elastic tenants leave their `128`-block slices completely empty while active elastic tenants (`160`-block working sets) and hog agents thrash inside their hard `128`-block cap.
- **Quantitative Breakdown (`sim.py`):**
  - Average HBM utilization falls to **`68.1%`** (**`31.9%` of HBM wasted idle**, vs **`99.3%`** under `FairPin-MultiTurnKV`).
  - Elastic tenant hit rate drops to **`71.1%`** (**`-17.0 pp`** below `FairPin-MultiTurnKV`'s **`88.1%`**).
  - Overall prefix hit rate plunges to **`52.3%`** (**`-20.5 pp`** below `FairPin-MultiTurnKV`'s **`72.8%`**), inflating average TTFT by **`1.33×`** (`63.3 ms` vs `47.6 ms`) and cutting Jain Fairness to **`0.927`**.
