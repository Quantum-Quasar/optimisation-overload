# Graveyard: Failed & Rejected Designs (`straggler-mitigation-tail-sync-allreduce`)

Every rejected design below is paired with its exact quantitative `breaks_at` threshold on 1K–32K GPU synchronous AllReduce clusters (`m=8` micro-batches, `t0=40 ms`, `T0=320 ms`, `2.5%` healthy jitter), verified by `sim.py` and `verify.py`.

## 1. Naive Full-Node Drain + Communicator Rebuild on Transient Stragglers
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Immediately cordon/drain the slow GPU's 8-GPU node and trigger an NCCL communicator rebuild (`T_drain = 18.0 s`) whenever a straggler appears.
- **Breaks At:** Any transient straggler duration `D` where `D * delta_step < T_drain` (`naive_drain_transient_loss_wall` in `proofs.lean`), and catastrophically at scale `N >= 4,096` GPUs where Poisson arrival rate `N * p_s` triggers dozens to hundreds of rebuilds. At `32,768` GPUs (`5×` stragglers, `400` steps), naive drain triggers **`223` communicator rebuilds**, inflating mean step time to **`10,966.1 ms`** (**`6.27×` slower than doing nothing** and collapsing effective goodput to **`3.3%`** vs `84.3%` for `TailShed-StragglerAR`).
- **Salvage:** Appropriate only for *persistent* hardware faults (uncorrectable ECC / dead NVLink) that fail to clear after a sustained CUSUM persistence window (`> 100` consecutive steps).

## 2. Unmitigated Synchronous AllReduce Barrier
- **Kind:** `known_barrier`
- **Strategy:** Execute fixed `m = 8` micro-batches per GPU with a strict synchronous AllReduce barrier (`max_i T_i + T_ar`).
- **Breaks At:** Fleet scale `N >= 4,096` GPUs under `2×–5×` transient stragglers (`order_stat_tail_barrier_ge_member` in `proofs.lean`). At `32,768` GPUs (`5×` stragglers), `>99%` of steps experience at least one active straggler, inflating mean step time to **`1,750.0 ms`** (`4.09×` slower than `TailShed-StragglerAR`) and collapsing cluster goodput to **`20.6%`**.
- **Salvage:** Zero overhead when `per_gpu_event_rate = 0.0` (small, isolated racks `< 256` GPUs).

## 3. Static Timeout Drop Without Micro-Batch Redistribution (Fixed `1.25×` Cutoff & Tight `<= 1.08×` Cutoff)
- **Kind:** `regime_inversion`
- **Strategy:** Enforce a static barrier timeout `T_cut = theta * T_0` and discard gradients from any GPU that misses the cutoff without redistributing its micro-batches.
- **Breaks At:**
  - **Statistical / Batch-Conservation Wall (`theta = 1.25`):** At `32,768` GPUs (`5×` stragglers), drops **`43,232` micro-batches** over `400` steps (`static_timeout_drop_loses_batch_size` in `proofs.lean`), breaking exact synchronous SGD equivalence while still paying a `25%` idle timeout margin (`440.4 ms` vs `427.4 ms` for `TailShed-StragglerAR`).
  - **False-Drop Tail Jitter Wall (`theta <= 1.08`):** Because the extreme-value maximum of `32,768` healthy log-normal GPUs (`sigma = 2.5%`) exceeds `1.08×` on every step, setting `theta = 1.08` causes **`400 / 400` false-positive drop steps** (`46,432` dropped micro-batches).
- **Salvage:** Useful only as a last-resort watchdog timeout (`theta >= 3.0`) to prevent infinite hang on silent kernel deadlocks.

## 4. Step-Level (Post-Step) CUSUM Detection Without Intra-Step Micro-Batch Shedding
- **Kind:** `gap`
- **Strategy:** Update CUSUM only at the end of all `m = 8` micro-batches (`1,600 ms` on a `5×` straggler) rather than monitoring per-micro-batch completion times inside the step.
- **Breaks At:** High-scale fleets (`N >= 16,384` GPUs) where new straggler arrivals occur on `> 50%` of steps (`223` arrivals in `400` steps at `32K` GPUs). Waiting one full unmitigated step per arrival inflates `32K @ 5×` mean step time from **`427.4 ms`** (`84.3%` goodput, intra-step shedding) to **`951.5 ms`** (`37.9%` goodput, `2.23×` worse).
- **Salvage:** Step-level CUSUM still works on smaller fleets (`<= 1K` GPUs) where straggler arrivals are rare (`< 2.5%` of steps).
