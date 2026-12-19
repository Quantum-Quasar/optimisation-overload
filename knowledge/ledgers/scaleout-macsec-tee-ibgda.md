# Ledger: Scale-Out Line-Rate MACsec/AES-GCM-256 TEE over 800G XDR IBGDA & Photonic OCS (`scaleout-macsec-tee-ibgda`)
- **Directory:** `scaleout-macsec-tee-ibgda/`
- **Audit Section(s):** Wave 26 — 2028+ Frontier #7 (Scale-Out Confidential Computing over 800G XDR IBGDA & Photonic OCS)
- **Verification Contract:** `python3 scaleout-macsec-tee-ibgda/verify.py` (`PASS`) + `/usr/bin/lean scaleout-macsec-tee-ibgda/proofs.lean` (`PASS`, 12 theorems, 0 sorry, 0 custom axioms) + `pytest -q scaleout-macsec-tee-ibgda/` (`PASS`)
- **Last Updated:** Wave 26 / Loop 2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LineRate-MACsec-CoalescedIBGDA`** (Inline AES-GCM-256 + Shared Peer-SA SRAM Co-Budgeting + Partitioned XPN IV + `W_rep=2048` Pipelining) | `[PROMISING]` | `0.76%` wire tax @ 4 KB MTU; **`9.55 us`** MoE All-to-All (`EP=64, B=8`, **`+3.37%`** vs plaintext `9.24 us`; `+2.57%` @ `B=16`); **`31.54×`** faster than F1 SW-Bounce (`11.47×–31.54×` across `EP=8..64`), **`9.80×`** vs F3 SA-Spill (`100%` vs `28.57%` SA hit, `0` spills), **`16.71×`** vs F4 Narrow-Replay (`0.00%` vs `57.00%` false drops); **`+0.0038%`** TTFT on 32K PD KV (`198.42×–391.84×` lower stall vs F1) | Bitwise-exact (`max_abs_err = 0.0`, `0` nonce collisions, `5/5` AEAD/OCS attack rejections, Lean 4 proved) | Requires MTU/slab coalescing (`>= 1 KB`, breaks at `64 B` micro-frames with `20%` framing tax), `P_peers <= C_sa` (`1,024` on CX-8), and `W_rep >= ceil(delta_ooo * PPS_max)` (`191` pkts @ 800G/8 us) |
| **`EpochPipelined-OCS-Attest`** (Dual-SA Async SPDM/DICE Overlap + Guard-Band-Folded Key Rotation + OCS Topology Hash Binding) | `[PROMISING]` | **`0.00%`** exposed attestation overhead (`0.00 us/step`) on Fast-OCS MoE (`106.11×` vs F2 Sync) and 671B training (`5.40×` vs F2 Sync); **`0.0018%`** on 800G XDR MoE (`1,938.51×` vs F2 Sync); bounded quote freshness `<= 2 * T_epoch` (`37.6–52.1 ms`); fail-closed rejection on OCS topology drift | Bitwise-exact + Lean 4 Theorems 6–7 | Breaks when epoch length `E < E* = ceil(T_attest / T_step)` (`E=64 < 106` at `176 us` exposes `+64.24%` / `113.06 us/step` stall) |
| **F1: Per-WQE Software AES-GCM-256 Bounce-Buffer Encryption** | `[NOT PROMISING]` | **`301.14 us`** MoE All-to-All at `EP=64, B=8` (**`31.54×`** slower); **`34,125 us`** 32K PD KV exposed stall (**`+81.29%`** TTFT blowup, `198.42×–391.84×` worse) | Exact roofline + Lean 4 Thm 4 | Host CPU VAES (`14.5 GB/s`) hits a `6.74×–13.48×` bandwidth wall against 800G XDR / 1.6T CPO and re-introduces host wake/OS jitter + PCIe bounce |
| **F2: Synchronous Per-Collective Remote Attestation Barrier** | `[NOT PROMISING]` | **`18,509.55 us`** XDR MoE (**`1,938.51×`** slower, `0.052%` duty cycle); **`18,676 us`** OCS MoE (**`106.11×`** slower, `0.94%` duty cycle); **`22.70 ms`** 671B training (`5.40×` slower) | Exact roofline + Lean 4 Thm 5 | `18.5 ms` SPDM/DICE quote verification + key handshake dominates sub-ms collectives |
| **F3: Per-QP Unshared Crypto-SA Allocation Overflowing CX-8 SA SRAM** | `[NOT PROMISING]` | `3,584` SAs (`64/peer` @ `EP=64`) > `1,024` CX-8 SA SRAM -> `28.57%` SA hit rate, **`93.55 us`** MoE (**`9.80×`** slower than shared peer-SA) | Exact SRAM model + Lean 4 Thm 8 | Host-DRAM PCIe SA context misses (`2.10 us`/WQE) serialize crypto offload whenever `P * q > C_sa` |
| **F4: Narrow Anti-Replay Window (`W_rep=64`) Under Multi-Rail / OCS Skew** | `[NOT PROMISING]` | **`57.00%`** false drops (`2,280 / 4,000` pkts in Monte Carlo @ `8 us` skew, `W*=191`) -> `150 us` Go-Back-N RTO storms, **`159.55 us`** MoE (**`16.71×`** slower) | Monte Carlo + Lean 4 Thm 11 | Any packet reordering lag `> W_rep` triggers false anti-replay drop and RDMA RTO storm |

## Reusable Verified Primitives (For Other Problems)
- **`schedule_co_budgeted_qps_and_sas(n_peers, c_qp_sram, c_sa_sram)`** (`scaleout-macsec-tee-ibgda/simulator.py`, Lean 4 `sa_sram_co_budget_invariant`): Guarantees `0` QPC spills and `0` MACsec SA SRAM spills (`100%` hit rate) for any scale-out collective with `n_peers <= C_sa` by sharing 1 hardware SA per peer pod.
- **`partitioned_xpn_iv(epoch, qp_id, seq)`** (`scaleout-macsec-tee-ibgda/simulator.py`, Lean 4 `partitioned_xpn_nonce_disjointness`): Strictly injective 96-bit AES-GCM-256 IV (`epoch || (qp_id << 40 | seq)`) enabling multi-QP shared-SA IBGDA with mathematically guaranteed `0` nonce collisions.
- **`required_replay_window_packets(line_rate_gbps, mtu_bytes, max_path_skew_us)`** (`scaleout-macsec-tee-ibgda/simulator.py`, Lean 4 `replay_window_zero_false_drop`): Closed-form minimum anti-replay window `W* = ceil(delta_ooo * PPS_max)` eliminating false drops over adaptive-routing / multi-rail / OCS fabrics.
- **`epoch_attestation_model` & `epoch_pipelined_zero_exposed_stall`** (`scaleout-macsec-tee-ibgda/simulator.py`, `proofs.lean` Thms 6–7): Dual-SA asynchronous attestation overlap with guard-band-folded key rotation (`E >= ceil(T_attest / T_step)` and `t_flip <= t_g => 0.00%` exposed stall, freshness `<= 2 * T_epoch`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Per-WQE software AES-GCM-256 bounce-buffer encryption on host CPU (AES-NI/VAES) over PCIe Gen5 for 800G XDR / 1.6T CPO collectives and PD KV transfers.
  - **`breaks_at`:** Link rate `B_hw > 2 * B_sw` (`100–200 GB/s` vs `14.5 GB/s` CPU VAES -> `6.74×–13.48×` bandwidth wall) and sub-50 us MoE collectives where host wake + PCIe bounce inflate `EP=64, B=8` latency `31.54×` (`301.14` vs `9.55 us`) and 32K PD KV exposed stall `198.42×–391.84×` (`+81.29%` TTFT).
  - **`salvage`:** AES-GCM-256 128-bit AEAD semantics and AAD binding remain identical when moved to NIC-inline hardware MACsec/XPN offload (`0.28 us` constant pipeline stage).
  - **`closeness`:** Viable only on legacy `<100G` NICs without inline crypto offload or control-plane metadata messages `<1 KB` off the data path.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Synchronous per-collective remote attestation barrier (SPDM/DICE quote + RIM check + key handshake) executed before every MoE All-to-All or training microbatch.
  - **`breaks_at`:** Whenever `T_attest` (`18.5 ms`) exceeds `~1%` of `T_step` (`T_step < 1.85 s`): inflates 800G XDR MoE decode `1,938.51×` (`0.052%` duty cycle), Fast-OCS MoE `106.11×` (`0.94%` duty cycle), and 671B training microbatches `5.40×` (`18.50%` duty cycle).
  - **`salvage`:** Exact SPDM/DICE/RIM quote verification and HKDF-SHA384 key derivation are preserved unchanged when overlapped asynchronously via `EpochPipelined-OCS-Attest` across `E >= ceil(T_attest / T_step)` steps.
  - **`closeness`:** Tolerable only for coarse batch jobs with `T_step >= 5 s` (`<0.4%` overhead).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Allocating 1 dedicated hardware MACsec/IPsec SA per active IBGDA QP (`q = 64` QPs/peer at `EP=64` -> `3,584` active SAs) on ConnectX-8 (`C_sa = 1,024` hot SA SRAM entries).
  - **`breaks_at`:** `P * q > C_sa` (`EP >= 32`: `66.67%` SA hit rate -> `3.29×` slowdown; `EP=64`: `28.57%` SA hit rate, `2,560` spilled SAs -> `9.80×` slowdown, `93.55` vs `9.55 us`).
  - **`salvage`:** Multi-QP parallelism per peer (`q* = floor(0.85 * C_qp / P)`) is retained with `0` SA spills by sharing 1 peer-pod SA and using `partitioned_xpn_iv` for per-QP nonce disjointness.
  - **`closeness`:** Revives only at small `EP <= 16` (`P <= 8`, where `8 * 64 = 512 <= 1,024`) or future HCAs with `>= 8K` on-chip SA SRAM.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Fixed narrow anti-replay window (`W_rep = 64` packets) deployed over multi-rail / adaptive-routing 800G XDR or reconfigurable photonic OCS links (`delta_ooo = 8.0 us`).
  - **`breaks_at`:** `W_rep < W* = ceil(delta_ooo * PPS_max)` (`64 < 191` packets at 800G XDR, 4 KB MTU, `8 us` skew): causes `57.00%` false anti-replay drops (`2,280 / 4,000` legitimate packets), triggering `150 us` Go-Back-N RTO storms and `16.71×` p99 latency blowup (`159.55` vs `9.55 us`).
  - **`salvage`:** Hardware sliding bitmap anti-replay protection achieves `0.00%` false drops and `100.0%` replay rejection once sized to `W_rep = 2048 >= W*`.
  - **`closeness`:** Works only on strictly single-path, in-order links (`delta_ooo < 2.6 us` at 800G XDR) with adaptive routing disabled.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `schedule_co_budgeted_qps_and_sas` to hierarchical pod-group SA sharing for `> 1,024` peer pods (`64K+` GPU clusters) where `P_peers > C_sa`.
- [ ] Co-verify constant-length encrypted MoE bucket padding (traffic-analysis side-channel defense) with `SlotSync-CPO-MoE` BvN slot schedules.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 26 — 2028+ Frontier #7:** `[Empirical Note — Promising]` `LineRate-MACsec-CoalescedIBGDA` + `EpochPipelined-OCS-Attest` extend NVLink-5 `CoalescedPipe-TEE` across scale-out 800G XDR IBGDA and 1.6T CPO Fast-OCS fabrics at `+2.57%–3.37%` MoE All-to-All overhead (`9.55 us` vs `9.24 us` plaintext at `EP=64, B=8`), `+0.0021%–0.0038%` 32K PD TTFT overhead, `0.00%` exposed OCS attestation stall, `0` SA SRAM spills, `0` nonce collisions, `0.00%` false replay drops, and `5/5` AEAD/OCS attack rejections (`scaleout-macsec-tee-ibgda/`, 12 Lean 4.36.0 core theorems, 0 `sorry`).
- **Wave 26 — 2028+ Frontier #7:** `[Empirical Note — Not Promising / Falsified]` Falsified four scale-out confidential-computing dead ends: (F1) per-WQE SW AES-GCM bounce buffers (`31.54×` slower MoE, `+81.29%` PD TTFT), (F2) synchronous per-collective attestation (`106.11×–1,938.51×` slower, `<1%` duty cycle), (F3) per-QP unshared SA allocation spilling CX-8 SA SRAM (`28.57%` hit rate, `9.80×` slower), and (F4) narrow `W_rep=64` anti-replay windows under `8 us` multi-rail skew (`57.00%` false drops, `16.71×` slower).
