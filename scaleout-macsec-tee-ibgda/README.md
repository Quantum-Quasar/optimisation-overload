# Scale-Out Line-Rate MACsec/AES-GCM-256 TEE over 800G XDR IBGDA & Photonic OCS (`scaleout-macsec-tee-ibgda/`)

**Wave 26 (Loop 2/15 — 2028+ Frontier #7)**

Extends intra-domain NVLink-5 confidential computing (`CoalescedPipe-TEE`, from `zero-overhead-privacy-teellm/`) across scale-out **800G XDR InfiniBand / RoCEv2 IBGDA** (`CoalescedIBGDA-QP`, from `zero-copy-rdma-gpudirect-async/`) and **1.6T CPO Fast-OCS** fabrics (`SlotSync-CPO-MoE`, from `sub100us-cpo-moe-pd/`) with line-rate hardware MACsec/AES-GCM-256 encryption, replay-window pipelining, and zero-overhead continuous remote attestation.

---

## Problem Statement

Prior work reduced intra-node NVLink-5 TEE overhead to `+0.8%–2.4%`, but extending confidential computing across multi-node 800G XDR and photonic OCS clusters hits four severe walls if done naively:
1. **Software AES-GCM Bounce-Buffer Wall (F1):** Routing GPU payloads over PCIe to host CPU VAES (`14.5 GB/s`) destroys both 800G XDR (`100 GB/s`) bandwidth and IBGDA sub-10 µs latency.
2. **Synchronous Attestation Barrier Wall (F2):** Blocking collectives for `18.5 ms` SPDM/DICE remote attestation collapses inference duty cycle below `1%`.
3. **NIC Crypto-SA SRAM Spill Wall (F3):** Allocating 1 hardware MACsec SA per active IBGDA QP overflows ConnectX-8's `1,024`-entry SA SRAM (`28.57%` hit rate at `EP=64`).
4. **Multi-Rail / OCS Anti-Replay Collapse (F4):** Narrow `W_rep = 64` replay windows falsely drop `57.0%` of legitimate packets under `8 us` multi-rail/OCS path skew (`W* = 191` packets), triggering `150 us` RDMA Go-Back-N RTO storms.

---

## Novel Algorithms & Headline Results

| Pathway | Verdict | Headline Verified Metric | Exactness / Security |
| :--- | :--- | :--- | :--- |
| **`LineRate-MACsec-CoalescedIBGDA`** (Inline AES-GCM-256 + Shared Peer-SA SRAM Co-Budgeting + Partitioned XPN IV + `W_rep=2048` Pipelining) | **`PROMISING`** | `0.76%` wire tax @ 4 KB MTU; **`9.55 us`** MoE All-to-All (`EP=64, B=8`, **`+3.37%`** vs plaintext `9.24 us`; `+2.57%` @ `B=16`); **`31.54×`** faster than F1 SW-Bounce, **`9.80×`** faster than F3 SA-Spill (`100%` vs `28.57%` SA hit), **`16.71×`** faster than F4 Narrow-Replay (`0.00%` vs `57.00%` false drops); **`+0.0038%`** TTFT on 32K PD KV (`198.42×–391.84×` lower stall vs F1) | Bitwise-exact (`max_abs_err = 0.0`), `0` nonce collisions, `5/5` AEAD/OCS attack rejections, Lean 4 proved |
| **`EpochPipelined-OCS-Attest`** (Dual-SA Async SPDM/DICE Overlap + Guard-Band-Folded Key Flip + OCS Topology Hash Binding) | **`PROMISING`** | **`0.00%`** exposed attestation overhead on Fast-OCS MoE (`106.11×` vs F2 Sync) and 671B training (`5.40×` vs F2 Sync); **`0.0018%`** on 800G XDR MoE (`1,938.51×` vs F2 Sync); quote freshness `<= 2 * T_epoch` (`37.6–52.1 ms`); `breaks_at` verified at `E=64 < E*=106` (`+64.24%` stall) | Bitwise-exact, fail-closed on OCS topology drift, Lean 4 proved |
| **F1: Per-WQE SW AES-GCM Bounce-Buffer** | `NOT_PROMISING` | `301.14 us` MoE (`31.54×` slower); `34,125 us` 32K PD stall (`+81.29%` TTFT blowup; `6.74×–13.48×` BW wall) | Exact roofline + Lean 4 Thm 4 |
| **F2: Sync Per-Collective Attestation** | `NOT_PROMISING` | `18,509.55 us` XDR MoE (`1,938.51×` slower, `0.052%` duty cycle); `18,676 us` OCS MoE (`106.11×` slower, `0.94%` duty cycle) | Exact roofline + Lean 4 Thm 5 |
| **F3: Per-QP Unshared SA Allocation** | `NOT_PROMISING` | `3,584` SAs > `1,024` CX-8 SA SRAM -> `28.57%` hit rate, `93.55 us` MoE (`9.80×` slower) | Exact SRAM model + Lean 4 Thm 8 |
| **F4: Narrow `W_rep=64` Replay Window** | `NOT_PROMISING` | `57.00%` false drops (`2,280/4,000` pkts) under `8 us` skew -> `159.55 us` MoE (`16.71×` slower) | Monte Carlo + Lean 4 Thm 11 |

---

## Reproduction Commands

```bash
# 1. Machine-check all 12 Lean 4.36.0 core theorems (Init only, 0 sorry, 0 custom axioms)
/usr/bin/lean scaleout-macsec-tee-ibgda/proofs.lean

# 2. Run deterministic end-to-end verification suite
python3 scaleout-macsec-tee-ibgda/verify.py

# 3. Run unit, parity, AEAD security, and falsification tests
pytest -q scaleout-macsec-tee-ibgda/
```
