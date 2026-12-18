# Cross-Lab Graveyard Synthesis v2 (`optimisation-overload`, Waves 1–23)

> **Prepared by:** Wave 24 (`graveyard-meta-analysis-v2`, 2026-12-18) for clean coordinator integration into `knowledge/GRAVEYARD_SYNTHESIS_V2.md`.
> **Coverage:** 100% programmatic extraction across all **108 committed labs** (`knowledge/ledgers/*.md` + `*/claim.json`), extending v1 (`58` labs, `250` entries, `7` archetypes, `10` laws) across Waves 14–23 (`+50` frontier, 2027+ silicon, compiler, multimodal, reliability, and SciAI labs).
> **Reproduce:** `python3 graveyard-meta-analysis-v2/analyze_graveyard_v2.py && python3 graveyard-meta-analysis-v2/verify.py`

---

## 1. Executive Census Across All 108 Committed Labs

Programmatic parsing of all **108** committed ledgers (`98` canonical 5-field structured graveyards + `10` Wave 1–3 legacy bulleted dead-end sections) and all **108** `claim.json` contracts yields:

| Corpus Metric | v1 (Waves 1–13) | v2 (Waves 1–23) | Delta |
| :--- | :---: | :---: | :---: |
| Committed research labs analyzed | 58 | **108** | `+50` (`+86.2%`) |
| Structured & legacy graveyard dead ends | 250 | **443** | `+193` (`401` 5-field + `42` legacy) |
| Ledger Pathway Verdict table rows | 468 | **785** | `312` `[PROMISING]` (`39.7%`), `61` `[MIXED]` (`7.8%`), **`412` `[NOT PROMISING]` (`52.5%`)** |
| `claim.json` `NOT_PROMISING` records | 106 | **295** | `+189` (still misses `148/443 = 33.4%` vs full ledger extraction) |
| Average dead ends logged per lab | 4.31 | **4.10** | `0` labs with 0 entries (`108/108` coverage) |

**Core Empirical Finding:** Across 108 committed labs, **more than half (`52.5%`, `412/785`)** of all tested optimization pathways were falsified as `[NOT PROMISING]` (up from `47.6%` in Waves 1–13). As research pushed into 2027+ physical, cryptographic, continual-learning, and storage envelopes (Waves 15–23), two entirely new failure classes — **Physical-Layer Thermal / Power / TEE-Crypto & Reliability** (`29` entries) and **Online OOD Drift / Continual Merging / Self-Play Collapse** (`32` entries) — emerged as first-class failure modes totaling **`13.77%`** of the full corpus.

---

## 2. The 9 Universal Failure Archetypes (`A1`–`A9`)

Every one of the **443** dead ends partitions cleanly (machine-checked in `proofs.lean`: `90 + 61 + 40 + 64 + 68 + 26 + 33 + 29 + 32 = 443`, `0` drops, `0` double-counts) into **9 Universal Failure Archetypes**:

| Archetype ID | Universal Failure Archetype | Count | Share | Distinct Labs | Canonical Signature |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`A1_ROOFLINE_BW_LATENCY`** | **Roofline / Bandwidth-Latency / Bit-Packing & Dispatch Inversion** | **90** | **20.32%** | 44 | Kernel/dequant/FSM/JIT/eager-launch overhead exceeds savings; non-power-of-2 bit straddles |
| **`A5_COMM_SYNC_STALENESS`** | **Communication / Staleness / Synchronization & Collective Wall** | **68** | **15.35%** | 30 | RLVR staleness $\tau \ge 4$, 64K stragglers, WAN RTT, QComm small-message inversion, RDMA/optical sync |
| **`A4_INFORMATION_LOSS`** | **Irreversible Information / Needle / Tail / Circuit Loss** | **64** | **14.45%** | 26 | KV eviction NIAH collapse, VLM/video OCR loss, prefix compaction spikes, mechanistic circuit pruning |
| **`A2_NUMERICAL_PRECISION`** | **Numerical Precision / Outlier / Cancellation / IEEE-754 Collapse** | **61** | **13.77%** | 36 | BF16/FP4/INT3 divergence, $\pm 12\sigma$ outlier clipping, missing backward SR/Hadamard, $\kappa \ge 10^4$ |
| **`A3_CAPACITY_CLIFF`** | **Register / TMEM / SMEM / HBM / ZNS-Storage & Sub-Page Capacity Cliff** | **40** | **9.03%** | 22 | Hopper 168-reg, Blackwell 512-col TMEM, 228 KB SMEM, ZNS WAF / 14 open-zone wall, zombie pages |
| **`A7_ALGORITHMIC_ASYMPTOTIC`** | **Algorithmic Asymptotic / Galactic Constant / Compiler-Search Trap** | **33** | **7.45%** | 12 | Unstructured sparsity $s < 95\%$, Strassen/galactic matmul, kernel attention, blind autotune search |
| **`A9_ONLINE_DRIFT_COLLAPSE`** | **Online OOD Drift / Continual Merging / Self-Play & Reward Collapse** | **32** | **7.22%** | 11 | Offline Split-CRC shift blowup, LoRA $1/K$ & subspace saturation, Condorcet self-play inversion, TTT $\eta\|k\|^2 > 2$ |
| **`A8_THERMAL_POWER_SECURITY`** | **Thermal / Power / Carbon / Privacy-TEE & Reliability (SDC/Preemption) Wall** | **29** | **6.55%** | 9 | NVL72 `85°C` PROCHOT straggler, `12s` coolant delay oscillation, `4 KB` TEE bounce-buffer blowup, SDC/preemption |
| **`A6_DESTRUCTIVE_COMPOSITION`** | **Destructive Cross-Layer Composition / Multi-Stage Compounding** | **26** | **5.87%** | 15 | "Turn everything on" SLO collapse, multi-stage silent compounding, schema/parser drift |

### Breakdown by Canonical `kind` & Hardware/System Tier

- **Canonical `kind` (443 total):** `hardware_wall` (`96`, `21.67%`), `regime_inversion` (`93`, `20.99%`), `counterexample` (`82`, `18.51%`), `known_barrier` (`66`, `14.90%`), `overhead_exceeds_gain` (`60`, `13.54%`), `false_step` (`33`, `7.45%`), `gap` (`11`, `2.48%`), `other` (`2`, `0.45%`).
- **Hardware/System Tier (443 total):** `Algorithmic/Numerical/Model` (`186`, `41.99%`), `GPU-HBM/Memory` (`87`, `19.64%`), `Thermal/Power/Facility/TEE` (`51`, `11.51%`), `Interconnect/Network` (`51`, `11.51%`), `GPU-SM/Registers/TMEM/SMEM` (`41`, `9.26%`), `CPU/SIMD/ASIC/Wafer` (`18`, `4.06%`), `Storage/CXL/ZNS/NVMe` (`9`, `2.03%`).

---

## 3. Wave-by-Wave Evolution (Waves 1–23)

| Wave Group | Labs | Dead Ends | Avg / Lab | Dominant Failure Modes |
| :--- | :---: | :---: | :---: | :--- |
| **Waves 1–3** (Foundational) | 13 | 53 | 4.08 | FP4 precision, KV eviction, SIMD/systolic rooflines, RLVR stragglers |
| **Waves 4–5 (+ W10 Loop-2)** | 10 | 56 | **5.60** | Loop-2 adversarial deep dives (`7.50/lab` W4, `6.00/lab` W5): DVFS inversion, 1-frame OCR |
| **Waves 6–9** (Systems & Agentic) | 20 | 79 | 3.95 | Ring-attn comm walls, codec/caching drift, LUT ceilings, FSM/cascade overhead |
| **Waves 11–13** (Kernels, Math, E2E) | 15 | 62 | 4.13 | Hopper 168-reg, 4 KB NVMe IOPS, BF16 $\kappa \ge 10^4$, RigL $s^* \approx 95\%$, E2E collisions |
| **Wave 14** (Meta-Synthesis & Audit v2) | 5 | 11 | 2.20 | Schema drift, legacy-parser drops, stray ELF binaries, static wall-clock tests |
| **Waves 15–16** (Frontier I & II) | 10 | 40 | 4.00 | Blackwell 512-col TMEM cliff, OOD conformal risk blowup, IEEE-754 bounds, Byzantine WAN |
| **Waves 17–18** (2027+ Silicon, Algo, TEE) | 10 | 40 | 4.00 | Carbon-migration stalls, `4 KB` TEE bounce-buffer, TTT $\eta\|k\|^2 > 2$, LoRA saturation, Condorcet inversion |
| **Waves 19–20** (Compilers, Paging, Embodied) | 10 | 41 | 4.10 | FP6/INT3 bit straddles, `69.6%` zombie pages, 2D Pow2 OOM, real-time VLA/duplex jitter |
| **Waves 21–23** (Post-Train, Thermal, ZNS, SciAI) | 15 | 61 | 4.07 | NVL72 `85°C` PROCHOT & `12s` coolant delay, ZNS `13.6×` WAF & `>14` open zones, SDC, ultra-long CP |

---

## 4. The 15 Universal Quantitative `breaks_at` Laws (`L1`–`L15`)

### Original 10 Laws (L1–L10, Waves 1–13, Updated with Waves 14–23 Evidence)

| # | Universal `breaks_at` Law | Exact Verified Threshold | Primary Source Lab(s) | Verified Escape Primitive |
| :- | :--- | :--- | :--- | :--- |
| **L1** | **Roofline / Overhead Inversion** | Overhead-to-savings ratio $\ge 1.0$ (warning $\ge 0.7$); eager dispatch `728` kernels = `64.4%–68.8%` stall | `cuda-persistent-warp-spec`, `dynamic-shape-ragged-compiler`, `fsm-cfg-constrained-overhead` | Register-tiled kernel fusion, CUDA Graphs below $T_{\text{cutoff}}^*$ |
| **L2** | **Numerical Conditioning Collapse** | BF16 Coupled-Newton $p=4$ explodes at $\kappa \ge 10^4$ (`rel_err = 8.009`); non-commuting warm-start `9.9%` error | `second-order-kfac-shampoo`, `e2e-training-stack-sim`, `soap-ddt24-codesign` | FP32 preconditioner state + `SR-CN` spectral scaling + block-1024 SOAP |
| **L3** | **FP4 / MXFP4 Missing Backward SR or Hadamard** | `All-SR` `+4.19%` loss; `FWHT+RTNE` `+1.94%`; `ocp_floor` `11×–16×` $dW$ Bias²; unrotated INT3 `2.237×` PPL | `mxfp4-hadamard-training`, `fp8-fp4-microscaling-formats`, `fp4-hybrid-bwd-quant` | RTNE Fprop + block-32 FWHT + backward-only SR (`Dgrad`/`Wgrad`) + E4M3 scales |
| **L4** | **Discrete Hardware Capacity Cliff** | Utilization $> 1.0\times$: Hopper `168`-reg cliff (`-46.2%` at `262 KB` SMEM), Blackwell `>256` cols/CTA TMEM (`2.39×–10.03×` slower), `4 KB` NVMe (`11.39×` drop) | `cuda-persistent-warp-spec`, `blackwell-tmem-megakernel`, `kv-tiering-cxl-nvme` | `setmaxnreg` 4-role split, `256`-col double-buffered TMEM, `AdaStage` $S^*$, `2 MB` NVMe chunks |
| **L5** | **Irreversible Information / Eviction Cliff** | Compression/pruning $R^* \ge 5.2\times$: compaction `< 5.19` turns `+2,131 ms` spike; permanent KV eviction `0.00` NIAH; `VisionZip` `0.00%` OCR | `e2e-agentic-rag-stack-sim`, `kv-eviction-quant-lab`, `vlm-token-pruning-lab` | Amortized compaction ($R \ge 6$) + reversible Tier-2 offload + sink/OCR anchors |
| **L6** | **RLVR Async Staleness & Straggler Wall** | Policy staleness $\tau \ge 4$ ($\bar{\tau} = 6.03\text{--}6.14$) explodes IS variance (`ESS < 6%`, `4.0%` Pass@1); static pool `+50%` GPUs `1.02×` | `rlvr-rollout-scheduling`, `e2e-rlvr-posttrain-sim`, `async-rlvr-beyond-tau2` | Partial-rollout streaming + bounded $\tau \le 2$ + token-level clipped IS |
| **L7** | **Small-Message Quantized Collective Inversion** | Payload $M < M^* \in [3.42, 4.47]\text{ MB}$: encode/decode exceeds wire savings (`0.73×–0.84×` at `64 KB`); hop-by-hop INT4 `31×` error | `quantized-comm-collectives`, `fp4-nvlink5-moe-alltoall` | Size-gated bypass ($M < 4.5\text{ MB} \to$ BF16/FP16) + hierarchical error-feedback INT4 |
| **L8** | **Unstructured Sparsity Tensor-Core Crossover** | Unstructured sparsity $s < 94.83\%$ (H100) / $s < 95.42\%$ (B200) is strictly slower than dense cuBLAS (`0.553×` at `90%`) | `sparse-training-rigl-24`, `soap-ddt24-codesign` | Hardware-native transposable 2:4 structured sparsity or $\ge 64 \times 64$ block-sparse |
| **L9** | **Destructive Cross-Layer Composition / Energy Inversion** | Stacking $\ge 3$ competing optimizations collides on SMEM/HBM/DVFS: `48.2×` energy inversion (`0.428 → 20.63 J/tok`), `66%–80.5%` silent RAG failures | `dvfs-energy-pareto`, `e2e-inference-stack-sim`, `composition-conflict-solver` | Pairwise collision audit (`composition-conflict-solver`) + roofline DVFS floor $f \ge f_{\text{ridge}}$ |
| **L10** | **Amdahl Unaccelerated Serial Stage Ceiling** | Unaccelerated serial fraction $f \ge 0.50$ strictly caps E2E speedup at $\le 1/f \le 2.0\times$ (fprop-only 2:4 capped at `1.20×`) | `sparse-training-rigl-24`, `rlvr-rollout-scheduling`, `e2e-rlvr-posttrain-sim` | Attack dominant serial stage first (64K stragglers, host dispatch, checkpoint sync) |

### 5 New 2027+ Universal Quantitative `breaks_at` Laws (L11–L15, Waves 15–23)

| # | New 2027+ `breaks_at` Law | Exact Verified Threshold | Primary Source Lab(s) | Verified Escape Primitive |
| :- | :--- | :--- | :--- | :--- |
| **L11** | **Thermal / Power Transient & Liquid-Manifold Delay Wall** | $T_j \ge 85^\circ\text{C}$ triggers PROCHOT (`0.40×` clock $\to$ **`2.50×`** 72-GPU rack barrier straggler; `133.97 kW > 120 kW` breaker); air cooling hits saddle-node thermal runaway at `74.68 kW/rack`; delay-blind PI with coolant delay $\tau_{\text{delay}} \ge 8\text{ s}$ oscillates **`28.01–33.13°C`** | `cooling-liquid-thermal-throttling`, `energy-carbon-aware-fleet-sched` | Smith-predictor `ThermoMPC-NVL72` (`<= 1.18°C` swing, `0` PROCHOT) + instantaneous $O(N)$ rack breaker clamp |
| **L12** | **Privacy / Crypto TEE Bounce-Buffer Granularity Wall** | Encrypted PCIe bounce-buffer chunk $B < B^* = L_{\text{fix}} \cdot B_{\text{eff}}$ (`444 KB` H100 CC, `782 KB` B200 TEE-I/O): `4 KB` per-token copies cause **`98.9×–161.7×`** PCIe blowup (`20.09×–25.09×` 70B decode slowdown); per-request attestation adds `+72.9%–89.5%`; FHE RNS-CKKS hits `235.8 s/tok` (`56,813×` slower) | `zero-overhead-privacy-teellm` | `CoalescedPipe-TEE` (`>= 4 MB` double-buffered slabs, `92 GB/s` B200) + `Q-EncKV` + session-cached attestation (`+1.45%–3.02%` overhead) |
| **L13** | **Online OOD Drift / Continual Merging / Self-Play Collapse** | Normalized instability index $\ge 1.0$: (a) offline Split-CRC under OOD shift (`60%–85%`) inflates risk `1.78×–2.27×` (`Peak200` `4.1×–5.2×`); (b) continual LoRA `1/K` averaging collapses at $K \ge 8$ (`13.81%` at $K=64$) and single-matrix orthogonal merge saturates at $K \cdot r + r_0 > d$; (c) verifier-free self-play hits Condorcet inversion at $p < 0.5$ (`100%` hallucinated rewards); (d) unclipped TTT $\eta \|k_t\|_2^2 > 2$ diverges to `6.43e8`/`NaN` | `online-conformal-agent-ood`, `continual-lora-merging-catastrophe`, `verifier-free-selfplay-rlvr`, `test-time-training-ttt-layers` | `Discounted-AdaCRC-KKT`, `OrthoMoE-LoRA` bank routing ($r_{\text{used}} \le \gamma d$), `ZoneOpt+DualAudit` ($p^*=0.5$), contractive TTT step clipping ($\eta \|k\|_2^2 \le 2$) |
| **L14** | **Storage / ZNS Write-Amplification & Open-Zone Wall** | Uncoalesced ZNS writes $s_{\text{write}} < A_{\text{zns}}$ (`256 KB` ZASL) force $\text{WAF}_{\text{pad}} = A_{\text{zns}}/s_{\text{write}}$ (`16×` at `16 KB`, blended `WAF = 10.69–13.60`, SSD burnout in `0.42–0.54 yr`); mixed KV+checkpoint zones drive GC `WAF = 2.88–2.98` (`52×–63×` read p99); concurrent streams $N_{\text{streams}} > 14$ (`max_open_zones`) collapse 48-rank throughput **`12.6×`** (`12.00 → 0.95 GB/s`) | `nvme-zns-cxl-checkpoint-tiering` | CXL 3.1 `256 KB` write-coalescing ring buffer + lifetime-segregated `ZoneSeg` zones (`WAF = 1.00`, $\le 14$ open zones, `0` GC stalls) |
| **L15** | **Non-Power-of-Two Bit-Packing & Sub-Page Alignment Wall** | Contiguous bit-packing with $32 \bmod b \ne 0$ (`b = 3, 5, 6`) forces `6.25%–12.50%` 32-bit straddles (`7.23–8.50 ops/wt > 3.48 ops/wt` B200 ALU budget $\to$ **`2.44×`** slowdown); `B_p = 1` token paging collapses HBM BW to `14.18%–19.79%`, while fixed `B_p = 64/256` leaves **`48.69%–69.64%`** zombie-page waste; 2D Pow2 padding wastes `88.1%–99.3%` FLOPs | `fp6-int3-weight-dequant-lut`, `sparse-kv-paged-attention-v4`, `dynamic-shape-ragged-compiler` | `SplitPlane-BitPack` (`4+2`, `2+1`) + register `WarpRecon-FP16` (`2.0 ops/wt`), `BuddySlab(64,8)` sub-page reclamation, DP-optimal 1D ragged bucketing |

---

## 5. `Graveyard-Guard v2`: Pre-Deployment 15-Law Dead-End Risk Scorer

`score_graveyard_risk_v2(...)` in `graveyard-meta-analysis-v2/analyze_graveyard_v2.py` evaluates all **15 Universal `breaks_at` Laws** in `<1 ms` on CPU (measured `<0.05 ms`/call), returning a monotone capped risk score in `[0, 100]` (machine-checked in `proofs.lean`), risk band, triggered laws, and verified escape primitives.

- **100% Separation on Expanded 16-Case Benchmark:**
  - **10/10** historical catastrophic dead ends across Waves 1–23 (covering Hopper 168-reg / Blackwell TMEM, BF16 $\kappa=10^4$ + MXFP4 no-SR, H100 RigL 90%, 64 KB QComm, RLVR $\tau=6$ + X1 stack, NVL72 `86.15°C` PROCHOT + `12s` delay PI, TEE `4 KB` bounce-buffer, offline OOD / TTT / LoRA collapse, `16 KB` ZNS `WAF = 13.6` + `24` open streams, and contiguous FP6 + `62%` zombie pages) are flagged **`HIGH_RISK_REVIEW_BEFORE_GPU` / `CRITICAL_DEAD_END_RISK`** (scores `25–100`).
  - **6/6** verified promising frontier regimes (`AdaStage + setmaxnreg + TMEM-MegaFuse`, `FP32 SR-CN SOAP`, `StreamRL τ=2 + 16 MB QComm`, `ThermoMPC-NVL72`, `CoalescedPipe-TEE 4 MB + Discounted-AdaCRC-KKT`, `ZoneSeg-CXL3 + SplitPlane-FP6 + BuddySlab`) score **`0` (`LOW_RISK_CLEAR`)**.
