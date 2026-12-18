# Cross-Lab Graveyard Synthesis (`optimisation-overload`, Waves 1–13)

> **Prepared by:** Wave 14 (`graveyard-meta-analysis`, 2026-12-18) for clean coordinator integration into `knowledge/GRAVEYARD_SYNTHESIS.md`.
> **Coverage:** 100% programmatic extraction across all **58 source labs** (`knowledge/ledgers/*.md` + `*/claim.json`).
> **Reproduce:** `python3 graveyard-meta-analysis/analyze_graveyard.py && python3 graveyard-meta-analysis/verify.py`

---

## 1. Executive Census Across All 58 Labs

Programmatic parsing of all 58 source ledgers (`48` canonical 5-field structured graveyards + `10` Wave 1–3 legacy bulleted dead-end sections) and all 58 `claim.json` contracts yields:

| Corpus Metric | Exact Verified Count | Source |
| :--- | :---: | :--- |
| Source research labs analyzed | **58** | `knowledge/ledgers/*.md` & `*/claim.json` |
| Structured & legacy graveyard dead ends | **250** | `208` structured 5-field + `42` legacy bulleted |
| Ledger Pathway Verdict table rows | **468** | `205` `[PROMISING]` (`43.8%`), `40` `[MIXED]` (`8.5%`), **`223` `[NOT PROMISING]` (`47.6%`)** |
| `claim.json` `NOT_PROMISING` entries | **106** | Canonical `claims` + legacy `verified_claims`/`dead_ends_falsified` |
| Average dead ends logged per lab | **4.31** | Range: `3.00/lab` (Wave 4 Verifier) to `7.50/lab` (Wave 4 Loop-2 W10) |

**Core Empirical Finding:** Nearly **half (`47.6%`)** of all optimization pathways tested across 58 labs were falsified as `[NOT PROMISING]`. Moreover, Loop-2 deep-dive labs (Wave 10 upgrades of Waves 4–5) uncovered **`1.7×` more dead ends per lab (`6.00–7.50` vs. `4.00–4.40`)** than Loop-1 passes because probing hardware roofs, adversarial distributions ($\pm 12\sigma$ outliers, 1-frame transient needles, diurnal shifts), and cross-layer stacks exposes sharp cliffs invisible on benign benchmarks.

---

## 2. The 7 Universal Failure Archetypes

Every one of the **250** dead ends partitions cleanly (machine-checked in `proofs.lean`: `64 + 43 + 14 + 34 + 43 + 23 + 29 = 250`) into **7 Universal Failure Archetypes**:

| Archetype ID | Universal Failure Archetype | Count | Share | Distinct Labs | Canonical Signature |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`A1_ROOFLINE_BW_LATENCY`** | **Roofline / Bandwidth-Latency Inversion** | **64** | **25.60%** | 33 | Kernel/dequant/FSM/launch overhead exceeds compute saved; memory-bound decode limits |
| **`A2_NUMERICAL_PRECISION`** | **Numerical Precision / Outlier / Cancellation Collapse** | **43** | **17.20%** | 27 | BF16/FP4 divergence, $\pm 12\sigma$ outlier clipping, missing backward SR/Hadamard, $\kappa \ge 10^4$ |
| **`A5_COMM_SYNC_STALENESS`** | **Communication / Staleness / Synchronization Barrier Wall** | **43** | **17.20%** | 19 | RLVR staleness $\tau \ge 4$, 64K stragglers, WAN RTT, AllReduce/AllToAll/ring stalls |
| **`A4_INFORMATION_LOSS`** | **Irreversible Information / Needle / Tail Loss** | **34** | **13.60%** | 13 | KV eviction needle collapse, VLM/video OCR loss, prefix compaction spikes, lossy codecs |
| **`A7_ALGORITHMIC_ASYMPTOTIC`** | **Algorithmic Asymptotic / Galactic Constant Trap** | **29** | **11.60%** | 9 | Unstructured sparsity $s < 95\%$, Strassen/galactic matmul, kernel attention vs. FlashAttention |
| **`A6_DESTRUCTIVE_COMPOSITION`** | **Destructive Cross-Layer Composition / Energy Inversion** | **23** | **9.20%** | 12 | DVFS race-to-idle inversion, "turn everything on" SLO collapse, multi-stage silent compounding |
| **`A3_CAPACITY_CLIFF`** | **Register / SMEM / HBM / Storage Capacity Cliff** | **14** | **5.60%** | 10 | Hopper 168-reg cliff, 228 KB SMEM overflow, 80 GiB HBM OOM, NVMe 4 KB IOPS wall |

### Breakdown by Canonical `kind` & Hardware/System Tier

- **Canonical `kind` (250 total):** `regime_inversion` (`56`, `22.4%`), `hardware_wall` (`50`, `20.0%`), `known_barrier` (`45`, `18.0%`), `counterexample` (`43`, `17.2%`), `overhead_exceeds_gain` (`35`, `14.0%`), `false_step` (`16`, `6.4%`), `gap` (`4`, `1.6%`), `other` (`1`, `0.4%`).
- **Hardware/System Tier (250 total):** `Algorithmic/Numerical/Model` (`116`, `46.40%`), `GPU-HBM/Memory` (`42`, `16.80%`), `Interconnect/Network` (`34`, `13.60%`), `CPU/SIMD/ASIC/Wafer` (`30`, `12.00%`), `GPU-SM/Registers/SMEM` (`22`, `8.80%`), `Storage/CXL/NVMe` (`6`, `2.40%`).

---

## 3. Wave-by-Wave Evolution (Waves 1–13)

| Wave | Labs | Dead Ends | Avg / Lab | Dominant Failure Modes |
| :--- | :---: | :---: | :---: | :--- |
| **Wave 1** (Foundational Loop 1/2) | 5 | 21 | 4.20 | Precision/FP4 (`mxfp4-hadamard-training`), SIMD/systolic rooflines |
| **Wave 2** (Opt, KV, Trellis, MPK) | 4 | 16 | 4.00 | Irreversible KV eviction, kernel launch overhead, optimizer conditioning |
| **Wave 3** (Agentic, DualPipe, Video, RLVR) | 4 | 16 | 4.00 | Straggler barriers, async staleness, pipeline bubbles |
| **Wave 4** (`cross-problem-verifier`) | 1 | 3 | 3.00 | Cross-lab schema drift & composition collisions |
| **Wave 4 (Loop-2 W10)** (DiLoCo, DVFS, RaBITQ, VLM) | 4 | 30 | **7.50** | Deep-dive adversarial stress tests (DVFS energy inversion, 1-frame OCR) |
| **Wave 5** (PD, SSM, MoE, SpecDec) | 4 | 17 | 4.25 | Disaggregation skew, SSM state decay, SpecDec batch crossover |
| **Wave 5 (Loop-2 W10)** (`mla-nsa-attention-lab`) | 1 | 6 | **6.00** | MLA/NSA attention-sink & memory-bandwidth boundaries |
| **Wave 6** (TTC, Coconut, Checkpt, CP) | 5 | 22 | 4.40 | Latent reasoning drift, ring-attention comm walls, checkpoint stalls |
| **Wave 7** (BLT, Distill, DataMix, Diff, Speech) | 5 | 21 | 4.20 | Mode collapse, codec/patch boundary loss, caching drift |
| **Wave 8** (T-MAC, Monarch, FP8/4, Wafer, Sketch) | 5 | 19 | 3.80 | LUT/SIMD ceilings, Monarch crossover, SRAM spill, sketching tail loss |
| **Wave 9** (ToolGraph, PDE, FSM, MultiAgent, V2) | 5 | 17 | 3.40 | FSM host overhead, PDE spectral aliasing, cascade miscalibration |
| **Wave 11** (WarpSpec, KV-Tier, FSDP, LoRA, QComm) | 5 | 20 | 4.00 | Hopper 168-reg cliff, 4 KB NVMe IOPS wall, 3.4–4.5 MB QComm crossover |
| **Wave 12** (FastMM, KernelAttn, OT, KFAC, RigL) | 5 | 23 | 4.60 | Galactic matmul constants, BF16 $\kappa \ge 10^4$, RigL $s^* \approx 95\%$ |
| **Wave 13** (4 E2E Stack Sims + Verifier W9–12) | 5 | 19 | 3.80 | Full-stack collisions, `48.2×` energy inversion, `66%–80.5%` silent RAG failure |

---

## 4. The 10 Universal Quantitative `breaks_at` Laws

Each law below is anchored directly in verified repo measurements and paired with its Lean 4 theorem (where applicable) and escape primitive:

| # | Universal `breaks_at` Law | Exact Verified Threshold | Primary Source Lab(s) | Verified Escape Primitive |
| :- | :--- | :--- | :--- | :--- |
| **L1** | **Hopper Uniform Register & SMEM Cliff** | `384` threads $\to$ `168` regs/thread (`56` regs/thread consumer spill vs. `224` demand); SMEM `S = 5 > S_max = 4` (`262 KB > 228 KB`) drops throughput **`-46.2%`** (`843.67 → 454.28 TFLOPS`) | `cuda-persistent-warp-spec` | `setmaxnreg` producer-consumer split + `AdaStage` $S^* = \lceil T_{\text{TMA}}/T_{\text{WGMMA}} \rceil + 1$ |
| **L2** | **BF16 Coupled-Newton Conditioning Collapse** | Condition number $\kappa \ge 10^4$ ($\epsilon = 10^{-6}$): native BF16 Coupled Newton-Schulz $p=4$ explodes to `rel_err = 8.009` (fails `1e-3` at all $\kappa \ge 10^1$); non-commuting warm-start silently errors `9.9%` at $\kappa=10^4$ | `second-order-kfac-shampoo`, `e2e-training-stack-sim` | FP32 preconditioner state (`rel_err = 8.7e-6` at $\kappa=10^4$) + `SR-CN` spectral scaling + block-1024 SOAP |
| **L3** | **FP4 / MXFP4 Forward-SR & Unrotated Outlier Collapse** | `All-SR` degrades val loss **`+4.19%`**; `FWHT + RTNE` (no backward SR) worsens floor to **`+1.94%`**; `B > 32` bleeds across E8M0 blocks; `ocp_floor` inflates $dW$ Bias² **`11×–16×`**; unrotated 2D block-$32\times 32$ loses `-2.92 dB` SQNR | `mxfp4-hadamard-training`, `fp8-fp4-microscaling-formats` | RTNE on Fprop + block-32 FWHT + SR strictly on Backward (`Dgrad`/`Wgrad`) + `ceil_max` / FP8-E4M3 scales |
| **L4** | **NVMe 4 KB Random-IOPS Bandwidth Wall** | Uncoalesced chunk size `< 64 KB` on Gen5 NVMe: at `4 KB`, 4×-RAID0 collapses **`11.39×`** (`56.0 → 4.92 GB/s`) and 1×-Gen5 collapses **`5.91×`** (`14.0 → 2.37 GB/s`); blocking NVMe fetch drives `p99_ITL = 253.11 ms` (`0.0%` 50 ms SLO) | `kv-tiering-cxl-nvme` | Coalesced `2 MB` chunks + `Lookahead+TierGate` admission ($p_{\text{reuse}} \ge p^*_{\text{reuse}} = 0.0715$) |
| **L5** | **Unstructured Sparsity Tensor-Core Crossover ($s^* \approx 95\%$)** | Any unstructured RigL sparsity $s < 94.83\%$ (H100-SXM5) or $s < 95.42\%$ (B200-SXM) is **strictly slower than dense cuBLAS** (`0.553×` at 90% sparsity) due to the `~19×` dense-to-sparse gap; forward-only 2:4 SR-STE is Amdahl-capped at `6/5 = 1.200×` | `sparse-training-rigl-24` | Hardware-native transposable 2:4 structured sparsity with exact matching + hysteresis-damped STE |
| **L6** | **RLVR Async Staleness & Straggler Wall ($\tau \ge 4$)** | Unbounded async staleness ($\bar{\tau} = 6.03\text{--}6.14$, or $\tau \ge 8$) explodes IS variance (`16.89–17.90`, $\text{ESS} < 6\%$), collapsing Pass@1 to `4.0%` (`TTT = INF`); static pool resizing (`+50%` GPUs) yields `1.02×` due to 64K serial stragglers | `rlvr-rollout-scheduling`, `e2e-rlvr-posttrain-sim` | Partial-rollout streaming + bounded staleness $Q_{\max} \le \tau_{\max} B_{\text{train}}$ ($\tau \le 2$) + token-level IS |
| **L7** | **Prefix Compaction & Irreversible Eviction Cliff ($R^* \ge 5.2$)** | Full-prefix compaction below $R^* = 5.19$ turns triggers `+2,131 ms` KV re-prefill spikes (`2.47×` p99 inflation with strict prefix routing); permanent KV eviction (`StreamingLLM`/`H2O`/`SnapKV`) collapses NIAH recall to `0.00` at 32K; `VisionZip` (`R=10%`) collapses dense OCR to `0.00%` | `e2e-agentic-rag-stack-sim`, `kv-eviction-quant-lab`, `vlm-token-pruning-lab` | Amortized compaction ($R \ge 6$ turns) + Tier-2 reversible offload + attention-sink/OCR-anchor preservation |
| **L8** | **Small-Message Quantized Collective Crossover ($M^* \approx 3.4\text{--}4.5\text{ MB}$)** | Below $M^* \in [3.42, 4.47]\text{ MB}$ (Hierarchical 2D NVLink+IB), encode/decode overhead exceeds wire savings (`0.73×–0.84×` slowdown at `64 KB`); hop-by-hop INT4 Ring AllReduce accumulates $\ge 31\times$ error variance at $P \ge 32$ ranks (`5.64–6.00 dB` SNR) | `quantized-comm-collectives` | Size-gated bypass ($M < M^*$ uses BF16/FP16) + hierarchical/error-feedback INT4 with Hadamard smoothing |
| **L9** | **DVFS & SpecDec Energy-Inversion Cliff** | Underclocking below $f_{\text{ridge}}(I) = 419.0\text{ MHz}$ ($B=64$, H100) inverts Joules/token upward (`+8.44%`); stacking $N=64$ SpecDec + `345 MHz` underclocking at $B \ge 32$ inverts energy **`48.2×`** (`0.428 → 20.63 J/tok`, `0.0%` SLO); static `350 W` H100 cap collapses SLO `93.9% → 9.4%` | `dvfs-energy-pareto`, `e2e-inference-stack-sim` | Roofline-aware frequency floor $f \ge f_{\text{ridge}}(I)$ + batch-gated SpecDec ($B \le B^*(N)$) + dynamic PD power sharing |
| **L10** | **Galactic Constant & Multi-Stage Silent-Failure Compounding** | Unfused Strassen on H100/B200 FP8 crosses over at $N^*(1) = 37,504 / 37,312$ (`0.851×` at $N=16,384$); $\omega=2.25$ crosses at $N^* \approx 8.5 \times 10^{12}$; stacking 3 uncalibrated RAG/agent approximations (`23.31%` + `8.4%` + `17.32%`) compounds to **`66.0%–80.5%` silent failures** | `fast-matmul-practical-crossover`, `e2e-agentic-rag-stack-sim` | Verify practical crossover $N^*(k)$ against hardware $I_{\text{ridge}}$; enforce end-to-end calibrated error budgets ($\sum e_i \le \epsilon_{\text{SLO}}$) |

---

## 5. `Graveyard-Guard`: Pre-Deployment Dead-End Risk Scorer

Before committing GPU hours to a new optimization or multi-layer stack, run `score_graveyard_risk(...)` in `graveyard-meta-analysis/analyze_graveyard.py`. It evaluates all 10 Universal `breaks_at` invariants in `<1 ms` on CPU and flags high-risk configurations (`risk_score >= 50` $\to$ `CRITICAL_DEAD_END_RISK`):

- **Validated Separation:** On 6 historical catastrophic dead ends from the repository (Hopper uniform 168-reg, BF16 Coupled-Newton $\kappa=10^4$, H100 RigL 90%, small-message 64 KB QComm, RLVR $\tau=6$ async, and `X1` full-stack naive inference), `Graveyard-Guard` achieves **100% detection (`6/6` flagged `HIGH/CRITICAL`, scores `25–100`)** while scoring verified `[PROMISING]` operating points (`AdaStage + setmaxnreg`, FP32 `SR-CN`, `OmniServe`, `StreamRL` $\tau \le 2$) at **`0` (`LOW_RISK_CLEAR`)**.
