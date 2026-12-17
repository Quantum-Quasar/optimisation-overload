# Ledger: Async/In-Memory Checkpointing & Elastic Straggler-Free Fault Recovery
- **Directory:** `async-checkpoint-recovery/`
- **Audit Section(s):** `Section 4.12`
- **Verification Contract:** `python3 async-checkpoint-recovery/verify.py` (`PASS` — 8/8 deterministic tests in <3s; `claim.json` verified)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **P1: Exact Renewal-Reward ETTR & Lambert-$W$ $\tau^*$** | `[PROMISING]` | Matches numerical optimization to **`< 1e-12`** and 90-day Poisson MC within **`< 1 pp`**; exposes **`+6.35 pp`** Young–Daly overestimate at 100K GPUs (`45.12%` vs. `38.77%`). | Exact (analytic) | Captures nested recovery-failure cascades ($e^{\lambda_c R}$) and nonlinear $e^{\lambda_c(\tau+\delta)}-1$ rollback loss where first-order Young–Daly breaks down. |
| **P2: Async 2-Stage D2H + Background PFS Flush (CheckFreq / TorchSnapshot)** | `[PROMISING]` | Lifts 30-day ETTR from `77.66%` $\to$ **`90.89%`** (16K), `65.49%` $\to$ **`81.75%`** (32K), and `32.43%` $\to$ **`46.69%`** (100K) when throttled to $\tau \ge t_{\text{flush}}$. | Exact (state, with CoW) | Eliminates blocking PFS write stalls, but remains capped at `46.69%` at 100K GPUs by `420s` cold NCCL restarts, `196s` PFS reads, and unmitigated stragglers. |
| **P3: Rack-Aware In-Memory P2P RDMA + Cold PFS Tier (Gemini / ByteCheckpoint)** | `[PROMISING]` | Achieves **`99.38%`** (1K), **`96.65%`** (8K), **`93.32%`** (16K), **`87.22%`** (32K), and **`61.81%`** (100K) 30-day ETTR; cuts local load from `196s` to **`~2.5s`**. | Exact (state) | Eliminates PFS load bottlenecks and enables sub-minute fast-tier snapshots; cold PFS tier (`~30 min` cadence) caps correlated rack-outage loss. |
| **P4: Elastic Hot-Spare ($\rho^*=0.50\%$–$0.75\%$) + In-Situ Rebind + Straggler Eviction (AccelPact / ElasWave / MegaScale)** | `[PROMISING]` | Sustains **`98.30%`** (8K), **`98.00%`** (16K), **`96.93%`** (32K), and **`92.66%`** (100K) cluster-wide ETTR (**`2.86×`** Sync PFS, **`+30.85 pp`** over InMem P2P); Weibull-invariant (**`0.30 pp`** spread across $\beta \in \{0.7, 1.0, 1.3\}$). | Exact (state & batch) | In-situ communicator rebinding (`~14s` @ 100K) + P2P DRAM load (`~2.5s`) keeps $\lambda_c R \ll 1$, eliminating nested-failure cascades and straggler drag; trails bare InMem P2P by `-0.21 pp` at 1K GPUs due to spare-pool capacity cost. |
| **P5: Synchronous Blocking PFS Checkpointing** | `[NOT PROMISING]` | Collapses to **`65.49%`** at 32K GPUs and **`32.43%`** at 100K GPUs (**`29.10%`** under Weibull wear-out $\beta=1.3$). | Exact (state) | `245s` blocking PFS writes + `420s` cold NCCL restarts collide with `30 min` cluster MTBF, triggering nested recovery-failure thrashing. |
| **P6: Every-Step Persistent / Unthrottled Async Checkpointing ($\tau = t_{\text{step}} < t_{\text{flush}}$)** | `[NOT PROMISING]` | Collapses 30-day ETTR to **`2.16%`** at 16K GPUs (**`93.45%`** backpressure stall, **`42.4×`** slower than throttled Async) and **`1.03%`** at 100K GPUs (**`45.6×`** slower). | Exact (state) | Exceeding PFS drain rate ($t_{\text{flush}} \approx 177\text{–}245\text{ s}$) stalls the GPU on every step waiting for host-RAM flush buffers to drain. |
| **P7: Naive Async D2H Without Double-Buffering / Copy-on-Write** | `[NOT PROMISING]` | Corrupts **`24/32` layers (`75%`)** with `max_abs_err = 0.2688` (vs. exact **`0.0`** for double-buffered CoW). | **Corrupted** (torn weights) | In-place optimizer updates mutate GPU weights mid-DMA, mixing parameters from steps $t, t+1, t+2, \dots$ in a single checkpoint. |
| **P8: In-Memory P2P Without Cold PFS Tier** | `[NOT PROMISING]` | Collapses to **`7.42%`** (16K, `8.5` resets/30d), **`6.12%`** (32K, `12.5` resets/30d), and **`1.44%`** (100K, `33.8` resets/30d). | Exact (until reset) | Any correlated rack/power outage (`3%` of hard faults) destroys volatile DRAM replicas simultaneously, resetting multi-day training progress. |
| **P9: Zero Hot-Spare Naive Elastic Shrinking (No LR/Batch Rescaling)** | `[NOT PROMISING]` | Increases steady-state excess loss by **`2.67×`** (`0.0160` vs. `0.0060` exact batch) and forfeits **`-9.52 pp`** (32K) to **`-30.43 pp`** (100K) ETTR from cold-restart fallback. | Approximate (degrades loss) | Shrinking active DP workers without scaling LR or microbatches inflates gradient noise variance by $D_{\text{base}}/D_{\text{active}}$ while starving fast recovery. |

## Reusable Verified Primitives (For Other Problems)
- **Exact Renewal-Reward ETTR with Nested Recovery Failures (`analytical_model.py:ettr_exact`):**
  $$\text{ETTR}_{\text{exact}}(\tau; \delta, R, \lambda_c) = \frac{\lambda_c \tau}{e^{\lambda_c R}\left(e^{\lambda_c(\tau + \delta)} - 1\right)}$$
  Captures both rollback work loss and nested-failure recovery cascades ($e^{\lambda_c R}$); verified against 90-day Poisson Monte-Carlo within `< 1 pp`.
- **Closed-Form Lambert-$W$ Optimal Checkpoint Interval (`analytical_model.py:optimal_tau_lambert_w`):**
  $$\tau^*_{\text{exact}} = \frac{1}{\lambda_c}\left(1 + W_0\!\left(-e^{-(1 + \lambda_c \delta)}\right)\right)$$
  Exact global maximizer of $\text{ETTR}_{\text{exact}}$ (verified to `< 1e-12` ETTR optimality error against numerical Brent optimization), replacing Young's $\sqrt{2\delta/\lambda_c}$ at high failure rates.
- **Async Backpressure-Bounded Stall Law (`analytical_model.py:architecture_analytical_metrics`):**
  $$\delta_{\text{eff}}(\tau) = t_{\text{snap}} + \max(0,\, t_{\text{flush}} - \tau), \quad R_{\text{eff}} = R + \min\!\left(1, \frac{t_{\text{flush}}}{\tau + \delta_{\text{eff}}}\right)\tau$$
  Exact analytical condition proving that async checkpoint cadence MUST satisfy $\tau \ge t_{\text{flush}}$ to avoid host-RAM/PFS backpressure collapse.
- **Hot-Spare Pool Sizing & Crossover Law (`analytical_model.py:optimal_hot_spare_fraction`):**
  Optimizes cluster-wide Goodput $(1 - \rho)\cdot \text{ETTR}_{\text{active}}(\rho)$ via Poisson upper-tail spare exhaustion $P(\text{Pois}(\mu_{\text{drain}}) \ge N_{\text{spare}})$ over combined hard-fault, rail-flap, and straggler-eviction drain rates.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)

- **`kind`:** `hardware_wall`
  - **`strategy`:** Synchronous blocking PFS checkpointing + cold NCCL job restarts at 32K–100K GPUs.
  - **`breaks_at`:** At $N_{\text{GPU}} = 100\text{K}$ ($\text{MTBF}_c = 30\text{ min}$), `12 TB` deduplicated PFS writes (`245s` under $\log_2$ metadata contention) + `420s` cold NCCL restarts collapse 30-day ETTR to **`32.43%`** (`29.10%` under Weibull wear-out $\beta=1.3$). First-order Young–Daly overestimates this by **`+6.35 pp`**.
  - **`salvage`:** Exact Renewal-Reward ETTR and Lambert-$W$ $\tau^*$ remain exact for any synchronous or exposed-stall tier.
  - **`closeness`:** Remains viable only for small clusters ($N_{\text{GPU}} \le 1\text{K}$, where Sync PFS still achieves `95.43%` ETTR) or if PFS write + restart drops below `< 20s`.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Checkpointing asynchronously to PFS on every training step ($\tau = t_{\text{step}} = 4\text{ s}$) to minimize rollback loss.
  - **`breaks_at`:** Whenever $\tau < t_{\text{flush}}$ (`177s` at 16K GPUs, `245s` at 100K GPUs), host-RAM flush buffers saturate and block every D2H snapshot for $t_{\text{flush}} - \tau$, collapsing 30-day ETTR to **`2.16%`** at 16K GPUs (`93.45%` backpressure stall, `42.4×` slower than throttled Async) and **`1.03%`** at 100K GPUs.
  - **`salvage`:** Async D2H double-buffering works cleanly once cadence is throttled to $\tau \ge t_{\text{flush}}$ (`90.89%` ETTR at 16K GPUs).
  - **`closeness`:** Step-level checkpointing is only viable over **in-memory RDMA P2P** where $t_{\text{p2p}} \approx 1.5\text{ s} < t_{\text{step}} = 4\text{ s}$ (zero backpressure).

- **`kind`:** `false_step`
  - **`strategy`:** Overlapping async D2H checkpoint transfers directly from live GPU parameter tensors without pinned double-buffering or copy-on-write (CoW) isolation.
  - **`breaks_at`:** Multi-step DMA streaming (`8` layers/step across `32` layers) while the GPU applies in-place optimizer steps tears **`24/32` layers (`75%`)**, producing `max_abs_err = 0.2688` against step-$t$ ground truth and corrupting weight-optimizer consistency.
  - **`salvage`:** Pipelined D2H overlap (`0.20×–0.25×` raw D2H exposed stall) is fully preserved when backed by pinned host double-buffers or CoW shadow pages (`max_abs_err = 0.0`).
  - **`closeness`:** Exact 1-mechanism fix: enforce CoW / double-buffered staging before releasing the optimizer step on each parameter shard.

- **`kind`:** `gap`
  - **`strategy`:** Deploying In-Memory P2P RDMA checkpointing alone (omitting the periodic cold PFS tier) to eliminate all storage I/O.
  - **`breaks_at`:** Under `3%` correlated rack/power failures, volatile peer DRAM replicas are lost simultaneously, causing `8.5` (16K), `12.5` (32K), and `33.8` (100K) catastrophic resets per 30 days and collapsing ETTR to **`7.42%` / `6.12%` / `1.44%`**.
  - **`salvage`:** Rack-aware P2P DRAM replication handles `97%` of faults (single-node + rail-isolated) in `~2.5s` load time.
  - **`closeness`:** Adding a low-frequency async cold PFS flush every `~30 min` (`tau_pfs >= 2 * t_pfs_w`, zero backpressure) immediately restores ETTR to `93.32%` (16K) / `87.22%` (32K) / `61.81%` (100K).

- **`kind`:** `counterexample`
  - **`strategy`:** Zero hot-spare elastic shrinking (dropping failed DP replicas without microbatch or LR rescaling) to avoid reserving idle spare GPUs.
  - **`breaks_at`:** During mid-run DP shrinkage (`16 -> 10 -> 6` replicas) on a WSD plateau without LR/batch rescaling, gradient noise variance scales by $D_{\text{base}}/D_{\text{active}}$ and increases steady-state excess loss **`2.67×`** (`0.0160` vs. `0.0060` exact batch). Operationally, zero spares also forfeit **`-9.52 pp`** (32K) to **`-30.43 pp`** (100K) ETTR when cold restarts replace in-situ swaps.
  - **`salvage`:** Proportional LR rescaling (`lr *= D_active / D_base`) restores loss to `0.0051`, and ElasWave microbatch resizing preserves exact global batch when HBM headroom exists.
  - **`closeness`:** Reserving just `0.50%` hot spares at 16K–100K GPUs eliminates both convergence drift and cold-restart thrashing, yielding `96.93%`–`98.00%` (16K–32K) and `92.66%` (100K) cluster-wide ETTR.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Reserving a `0.50%` hot-spare pool on small clusters ($N_{\text{GPU}} \le 1\text{K}$).
  - **`breaks_at`:** At $N_{\text{GPU}} = 1\text{K}$ ($\text{MTBF}_c = 50\text{ h}$), reserving `0.50%` idle GPUs costs `-0.50 pp` cluster-GPU-hours while avoiding only ~14 cold restarts/30d, causing Elastic+Hot (`99.17%`) to trail bare InMem P2P (`99.38%`, `-0.21 pp`).
  - **`salvage`:** Hot spares become strictly net-positive at $N_{\text{GPU}} \ge 8\text{K}$ (`+1.65 pp` at 8K, `+4.68 pp` at 16K, `+9.71 pp` at 32K, `+30.85 pp` at 100K).
  - **`closeness`:** Use `rho = 0` (bare InMem P2P + cold PFS) below `~2K–4K` GPUs, and activate `0.50%–0.75%` hot spares + AccelPact/ElasWave at `>= 8K` GPUs.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend the discrete-event simulator with **silent data corruption (SDC)** injection and periodic lightweight checksum/parity verification cost vs. undetected divergence rollback.
- [ ] Model **hierarchical MoE expert-sharded checkpointing** (decoupling frequently-updated router/shared weights from sparse expert weights) to reduce P2P RDMA replication traffic by `2×–4×`.
- [ ] Couple `async-checkpoint-recovery` with `diloco-demo-comms` (Section 4.6.3) to compare monolithic 100K-GPU Elastic+Hot-Spare (`92.66%` ETTR) against 4×25K-GPU geo-isolated DiLoCo islands where single-island faults never stall peer islands.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.12 (Exact Renewal-Reward ETTR & Sync/Async Limits):** `[Empirical Note — Promising / Not Promising]` Exact Renewal-Reward analysis with Lambert-$W$ $\tau^*$ (`async-checkpoint-recovery/`) shows first-order Young–Daly overestimates Sync PFS Goodput by **`+6.35 pp`** at 100K GPUs due to nested recovery-failure cascades ($e^{\lambda_c R}$). In 30-day Monte-Carlo stress tests (`12 TB` state, `50K h` per-GPU MTBF, correlated rack/rail faults + stragglers), **Sync PFS** is `[Not Promising]` at frontier scale (`65.49%` @ 32K, `32.43%` @ 100K), **every-step PFS** collapses to **`1.03%–2.16%`** (`42×–46×` slower due to backpressure when $\tau < t_{\text{flush}}$), and **naive async D2H without CoW** tears `75%` of layers (`max_abs_err = 0.2688` vs. `0.0`).
- **Section 4.12 (Two-Tier In-Memory P2P + Elastic Hot-Spare & Straggler Eviction):** `[Empirical Note — Promising / Regime Boundary]` Pairing rack-aware **In-Memory P2P RDMA** + periodic cold PFS tier with a **`0.50%–0.75%` hot-spare pool**, in-situ NCCL rebinding (`~14s`), and 3-step straggler eviction sustains **`98.00%`** (16K), **`96.93%`** (32K), and **`92.66%`** (100K) 30-day cluster-wide ETTR (**`2.86×`** Sync PFS, Weibull-invariant within `0.30 pp` across $\beta \in \{0.7, 1.0, 1.3\}$). Omitting the cold PFS tier collapses ETTR to **`1.44%–7.42%`** under `3%` correlated rack faults (`[Not Promising]`), zero-spare naive elastic shrinking without LR/batch rescaling inflates excess loss **`2.67×`** (`[Not Promising]`), and reserving hot spares exhibits a small-cluster regime inversion at `1K` GPUs (`99.17%` vs. `99.38%` bare InMem P2P).
