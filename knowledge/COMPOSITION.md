# Cross-Problem Composition & Interference Map (`optimisation-overload`)

> **Date:** 2026-12-18  
> **Quantitative Auditor:** `python3 cross-problem-verifier/composition_audit.py` (reads verified `claim.json` contracts from all 13 completed labs and checks every numerical invariant below).  
> **Scope:** Maps how verified wins across the 13 completed Labs 1–13 compose multiplicatively, compose sub-multiplicatively, or collide destructively over shared hardware/algorithmic budgets (GPU registers, SMEM, HBM capacity, KV reuse horizon $R^*$, outlier distributions, and batch-size amortization).

---

## 1. Multiplicative & Synergistic Stacks

### Stack 1: Low-Latency LLM Inference Decode Stack
**Components:** `kv-eviction-quant-lab` (`KIVI-2b/3b + Quest`, $G=P=32$) $\times$ `mpk-megakernel-sched` (H100 4-Way Attn-Safe Hybrid Sub-Megakernel / B200 2-Way Hybrid-2 + DP-Optimal CUDA Graph Bucketizer) $\times$ `fused-topp-xgrammar` (`SUBTILE=128` + 16-Bin Online Log-Histogram + Atomic Split-$V$)

| Pipeline Stage | Winning Primitive | Verified Gain | Composition Axis |
| :--- | :--- | :--- | :--- |
| **KV-Cache Attention** | `KIVI-2b+Quest` ($G=P=32$, 0 extra metadata bytes) | **`5.71×`** KV capacity (`+82.48%`), **`+96.11%`** KV HBM BW saved, `1.00` NIAH recall (`KIVI-3b`: `4.21×`, `91.7%` dense passkey = FP16) | Memory capacity & attention HBM BW |
| **Layer Projections & Launch** | H100 4-Way Attn-Safe Sub-Megakernel (`<=160` regs, 0 spills) + DP-Optimal Bucketizer (`11.21%` waste) | **`1.49×`** vs Eager (`1.35×–1.70×` idealized), **`1.087×`** vs Piecewise CG (`147.3` vs `160.1 µs`), **`6.05×`** vs spilling monolithic MPK (`891.8 µs`); B200 Hybrid-2 captures `85.6%–87.9%` (`2.04×` vs Eager) | Kernel launch latency & activation HBM traffic |
| **Vocab Logit Sampling** | `SUBTILE=128` + $8\text{ KB}$ SRAM compaction + 16-Bin Online Log-Hist + Atomic Split-$V$ ($B\le 8$) | **`2.91×`** H100 $B=1$ (`13.00 -> 4.46 µs`), **`5.62×`** H100 $B=64$ (`47.37 -> 8.43 µs`), **`5.36×–90.74×`** HBM cut, $\text{TVD}=0$ | Vocab-head HBM BW & rejection rounds |
| **Composed Stack (H100)** | Isolated Attention + 4-Way GEMM Sub-MPK + Isolated Fused Sampling | **`2.49×`** conservative modeled $B=1$ decode latency speedup (Amdahl stages `45%/48%/7%`) $\times$ **`5.71×`** max batch/context concurrency | **Disjoint sequential stages** — compose cleanly when register boundaries are respected |

**Optional Domain Extensions:**
- **CPU-Offloaded Engram Tables (`engram-cpu-benchmark`):** `A1_AVX512_IFMA` (`7.29×` ID calc, `57.93 ns/tok`) + `B4_Adaptive_Gate` (`1.15×–1.47×` 0-ULP fused projection) composes orthogonally on host CPU while GPU executes transformer layers.
- **Edge Systolic Accelerators (`gemmini-subarray-dequant` × `mxfp4-hadamard-training`):** Adaptive WS Sub-Arrays (`3.26×–3.99×` decode/SpecDec speedup, `0%` bank stalls, `0%` clock drop) paired with online Walsh–Hadamard rotation lifts edge MXFP4 outlier SQNR from `15.25 dB` toward `>18 dB` while preserving MXFP4's `39%` lower dequant energy (`0.11 pJ/weight`).
- **Video DiT Serving (`video-sparse-attn-lab`):** `Hybrid-STA+5%-DualRep` (`3.81×` FLOP cut, `16.9×` re-entry L2 cut) $\times$ `SageAttention2` (`1.97×` smoothed INT4/FP8) composes multiplicatively to **`6.43×–7.27×`** H100 attention speedup.

---

### Stack 2: Frontier Pre-Training Stack (MoE & Dense)
**Components:** `muon-vs-adamw-opt` (Polar-Express 3-step Int8 Block-64 Muon + Split Q/K/V + Moonlight RMS) $\times$ `mxfp4-hadamard-training` (2D Block-$32\times 32$ Weight Scaling + Dual-Axis Hadamard + Bwd-SR, or NVFP4) $\times$ `dualpipe-zbv-scheduler` (`DualPipeV` / `ZB-V`)

| Training Axis | Winning Primitive | Verified Gain | Memory Impact |
| :--- | :--- | :--- | :--- |
| **Optimizer Convergence** | `Muon-PE3` + Int8 Block-64 Mom + Split Q/K/V | **`2.10×`** wall-clock, **`1.78×`** FLOP efficiency (`+0.0001 nats` vs FP32 Muon) | **`7.53×` less optimizer state** (`1.06` vs `8.00 B/2D-param`) |
| **Low-Precision GEMMs** | 2D Block-$32\times 32$ Dual-Axis Hadamard + Bwd-SR (or NVFP4) | **`~2.0×–2.5×`** modeled Blackwell FP4 step speedup (`+0.34%–0.35%` val loss vs BF16, `0.00000` Fprop/Dgrad mismatch) | Single quantized weight layout (`0` double-quantization) |
| **Pipeline & MoE Overlap** | `DualPipeV` (MoE) / `ZB-V` (Dense) | **`1.330×–1.439×`** MoE speedup over `ZB-V` ($\rho=0.75\text{--}1.00$); cuts dense bubble `17.95% -> 4.95%` | **`1.0×` weight memory** (vs `2.0×` for original `DualPipe`) |
| **Composed Training Stack** | Orthogonal multiplication (Steps $\times$ GEMM Throughput $\times$ Pipeline Util) | **`2.79×–3.02×`** iso-precision BF16 (Hopper); **`5.59×–7.55×`** modeled Blackwell FP4 | **`9.06 B/param`** vs `16.00 B/param` FP32-AdamW (**`-43.4%` state**) vs `43.28 B/param` anti-pattern (`DualPipe 2×` + `SOAP-2S`) |

---

### Stack 3: Agentic Serving & RLVR Post-Training Stack
**Components:** `rlvr-rollout-scheduling` (`StreamRL` $\tau_{\max}=2$ + DAPO Clip-Higher + Adaptive-$G$ + Tail-Gated `EAGLE-3`) $\times$ `agentic-cache-speculation` (`bounded_p2c` + tail-only cache-aware pruning + `paste_gated`) $\times$ `fused-topp-xgrammar` (Pathway D Speculative Grammar Verification)

- **Non-Double-Counted RLVR Gain:** `StreamRL` ($\tau_{\max}=2$) delivers **`2.07×–2.41×`** over colocated `veRL` by eliminating the batch-end 64K straggler barrier, while `EAGLE-3` delivers **`2.44×–2.51×`** exact on-policy straggler speedup. Because both attack the 64K straggler tail, they compose **sub-multiplicatively** (`~2.79×–3.74×` combined step speedup rather than naive `5.5×`), with `EAGLE-3` accelerating per-replica serial generation during `StreamRL`'s low-batch tail phases ($B \le 8$).
- **Multi-Turn Agentic & Structured Output Synergy:** Pairing `agentic-cache-speculation`'s Unified Controller (**`1.48×`** p99 task completion, **`3.04×`** lower p99 TTFT, `0` invalidations) with `fused-topp-xgrammar` Pathway D (**`99.53%`** 1-pass resolution, **`9.59×–37.39×`** HBM cut on $\gamma=4\text{--}8$ grammar-constrained drafts) accelerates both tool-call latency and structured JSON/code rollout verification with **0 illegal tokens**.
- **Exact Retrieval Sidecar (`hybrid-wand-bounds`):** For RAG-augmented agentic workflows, C++20 AVX-512 co-clustered Hybrid BMW (`min_env_int8` + Dense Warm-Start $W=\lceil k/B\rceil$) delivers **`13.8×–115.8×`** exact top-$k$ retrieval speedup (`0.24–1.70 ms` at $N=100\text{K}$, `0` false skips) without competing for GPU HBM.

---

## 2. Destructive Interferences & Resource Collisions

| ID | Colliding Labs | Severity | Exact Quantitative Mechanism | Safe Architectural Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | `mpk-megakernel-sched` × `fused-topp-xgrammar` / `trellis-rate-distortion` | **HIGH** | Hopper hits its warp-group occupancy cliff at **`168 regs/thread`** and loses to Piecewise CG at **`R* = 184 regs/thread`** (`3.4×–6.1×` collapse above `255` regs due to L1/HBM spill). Fusing 16-bin sampling (`~48` regs + `8 KB` SRAM) or TCQ decode state into H100's 4-way sub-megakernel (`160` regs) pushes demand to **`~208+ regs/thread`**, tripping the spill cliff. | Keep ragged Attention (`KIVI+Quest`) and `fused-topp-xgrammar` as **separate adjacent CUDA-Graph nodes** on H100 (`<=160 regs/thread`, 0 spills). Fuse into 2-way megakernels only on Blackwell B200 TMEM (`R* = 240–312`). |
| **C2** | `trellis-rate-distortion` × `mxfp4-hadamard-training` / `video-sparse-attn-lab` | **HIGH** | Zero-rotation `CurveTQ-LDL` beats `Hadamard+TCQ` by `2.33×–3.09×` on well-behaved layers ($\lesssim 4\sigma$), **but collapses `25.1×` worse** at $K=4$ under $1\%$ $\pm 12\sigma$ weight outliers (Regime R3). Similarly, 2D Block-$32\times 32$ MXFP4 *without* Hadamard loses **`-2.92 dB`** SQNR, and unsmoothed `SageAttention2` degrades **`5.3×`** (`RelL2 0.0362` vs `0.0068`). | Gate zero-rotation `CurveTQ-LDL` strictly to layers with $\max |w| / \sigma \le 4.0$; mandate online FWHT (`mxfp4-hadamard-training`) or channel-mean smoothing (`video-sparse-attn-lab`) on all outlier-heavy layers. |
| **C3** | `agentic-cache-speculation` × `kv-eviction-quant-lab` | **HIGH** | Full-prefix compaction invalidates downstream KV caches and is strictly net-negative below $R^* = 5.19$ turns (H100 BF16) or $R^* = 11.61$ turns (H200 FP8). Composing with `KIVI-2b+Quest` (`5.71×` smaller KV, `+96.11%` BW saved) cuts per-turn KV read cost proportionally, driving **$R^* \ge 29.6$ turns** (and $>100$ turns with Quest page skip) — making eager full-prefix compaction almost always destructive. Meanwhile, permanent eviction (`H2O`/`SnapKV`) causes **`0.00` NIAH recall** across multi-turn agent trajectories. | Pair `KIVI-2b/3b+Quest` strictly with **zero-invalidation tail-only tool pruning (`A2`)** and `bounded_p2c` routing; trigger full compaction *only* when an HBM capacity eviction cliff is unavoidable. |
| **C4** | `dualpipe-zbv-scheduler` × `muon-vs-adamw-opt` | **MEDIUM** | Original `DualPipe` doubles weight memory (`2.0×` weights, `0.95×` dense slowdown vs `ZB-V`); pairing it with `SOAP-2S` (`4.16×` AdamW state) balloons memory to **`43.28 B/param`**. Furthermore, splitting a fixed global batch across $M \ge 2P$ pipeline micro-batches without scaling global batch pushes `Muon` toward its tiny-batch noisy cliff (`B=8`: **`0.75×`** wall-clock / **`0.55×`** FLOPs vs AdamW). | Pair **`DualPipeV` (`1.0×` weights)** with **Int8 Block-64 `Muon-PE3` (`1.06 B/2D-param`)** and accumulate gradients across all $M \ge 2P$ micro-batches so Polar-Express runs once per global batch $B \ge 128$ (`<1.7%` overhead). |
| **C5** | `gemmini-subarray-dequant` × `rlvr-rollout-scheduling` / SpecDec | **MEDIUM** | `K-Split OS` beats WS Sub-Arrays by `1.10×` at $T=1$, but suffers a razor-sharp crossover at **`T* = 2`**, regressing **`1.82×–8.86×`** for all $T \ge 2$ — colliding directly with speculative decoding (`EAGLE-3`, $T=4\text{--}8$). | Deploy **Adaptive WS Sub-Arrays $d^*(T)$ + XOR-Swizzled SRAM** (`0.0%` bank stalls), which peaks at `79%–99%` MAC utilization precisely during $T=4\text{--}16$ speculative verification. |

---

## 3. Master Compatibility Matrix (Quick Reference)

| Combination | Verdict | Key Guardrail |
| :--- | :--- | :--- |
| `KIVI-2b/3b+Quest` + `MPK 4-Way Hybrid` + `Fused Top-p/XGrammar` | **SYNERGISTIC** | Keep Attention & Sampling outside the `<=160`-reg GEMM sub-megakernel |
| `Int8 Muon-PE3` + `2D-W Dual-Had / NVFP4` + `DualPipeV` | **SYNERGISTIC** | Enforce `DualPipeV` (`1×` weights) & global batch $B \ge 128$ |
| `StreamRL (tau<=2)` + `Tail-Gated EAGLE-3` + `Unified Agentic Ctrl` + `Pathway-D Spec-Grammar` | **SYNERGISTIC** | Gate `EAGLE-3` to $B \le 8$, `PASTE` to read-only $\hat{p} \ge p_{\text{econ}}^*$ |
| `Hybrid-STA+DualRep` + `SageAttention2` | **SYNERGISTIC** | Keep channel-mean smoothing enabled (`RelL2 0.0068`) |
| `Gemmini Adaptive WS Sub-Arrays` + `Online FWHT` + `MXFP4 LUT` | **SYNERGISTIC** | Require 1-stage pipeline (`0%` clock drop) & XOR bank swizzle (`0%` stalls) |
| `Monolithic MPK` + `Fused Top-p/XGrammar` (on H100) | **COLLISION (C1)** | Exceeds `168`/`184` reg cliff $\implies$ `3.4×–6.1×` spill collapse |
| `CurveTQ-LDL (no rotation)` + `Outlier-Heavy LLM Layers (±12σ)` | **COLLISION (C2)** | `25.1×` MSE blowup; gate on $\max |w|/\sigma \le 4.0$ |
| `Eager Full-Prefix Compaction` + `KIVI+Quest` | **COLLISION (C3)** | Pushes $R^* \ge 29.6$ turns; use tail-only pruning (`A2`) instead |
| `Original DualPipe (2× weights)` + `SOAP-2S` or `Tiny-Batch Muon (B=8)` | **COLLISION (C4)** | `43.28 B/param` HBM blowup / `0.75×` Muon slowdown |
| `Gemmini K-Split OS` + `EAGLE-3 Speculative Decoding (T=4..8)` | **COLLISION (C5)** | `1.82×–8.86×` regression past $T^*=2$ |

---

# Cross-Problem Composition & Interference Addendum — Waves 4–8 (Labs #14–38)

> **Date:** 2026-12-18  
> **Verifier:** `verifier-wave-5-to-8` (`python3 verifier-wave-5-to-8/verify.py` audits every numerical invariant below directly against the verified `claim.json` contracts across Waves 4–8).  
> **Scope:** Extends `knowledge/COMPOSITION.md` (Stacks 1–3, Collisions C1–C5 from Waves 1–3) with 6 newly verified cross-wave multiplicative stacks (**Stacks 4–9**) and 8 destructive resource/algorithmic collision guardrails (**C6–C13**) spanning all 25 labs in Waves 4–8.

---

## 1. Newly Verified Cross-Wave Multiplicative Stacks (Stacks 4–9)

### Stack 4: Long-Context Disaggregated Serving & Context-Parallel Stack
**Components:** `mla-nsa-attention-lab` (Absorbed MLA + Hybrid MLA-NSA) $\times$ `disaggregated-pd-routing` (Layer-Wise Pipelined Dynamic PD / Mooncake Pool) $\times$ `context-parallel-ring-attn` (Per-Doc Zig-Zag MLA Latent Ring / USP 2D Hybrid) $\times$ `dvfs-energy-pareto` (SLO-Aware Phase/Kernel DVFS)

| Stage / Axis | Winning Primitive | Verified Gain | Composition Axis |
| :--- | :--- | :--- | :--- |
| **KV Representation & Attention** | Absorbed MLA (`1,152 B/tok`) + Hybrid MLA-NSA (`1,224 B/tok`) | **`3.56×`** KV cut vs GQA-8 (`28.44×` vs MHA), **`120.89`** FLOPs/B AI (vs `8.0` GQA-8); **`47.91×`** (128K) to **`54.34×`** (512K) attn speedup, `1.0` NIAH recall | KV capacity, decode AI & long-context FLOPs |
| **Prefill/Decode Serving** | Layer-Wise Pipelined Dynamic PD + Mooncake KV Pool | **`7.7×`** B200 100G goodput (MLA-pipe vs GQA-block); **`5.09×`** Mooncake / **`3.96×`** Dynamic PD diurnal speedup vs static 4:4 (`90.8%–98.6%` SLO) | TTFT/TPOT isolation & KV transfer overlap |
| **Context Parallelism** | MLA Latent Zig-Zag Ring (`U=1`) / GQA-8 USP 2D Hybrid (`U=8`) | MLA cuts 400G RDMA overlap threshold $(L/\text{CP})^*$ **`8.9×`** (`3,462 -> 389` tok), holding **`70.0%`** peak FA3 MFU (`0.0%` exposed comm, `2.53×` over Ulysses); USP hits **`6.11×`** over Pure Ring on GQA-8 32K/CP=64 | Inter-node RDMA overlap & causal load balance |
| **Cluster Energy** | Phase/SLO-Aware Kernel DVFS | **`28.16%`** H100 / **`29.19%`** B200 energy cut at **`93.9%–99.4%`** joint SLO (`40.94%` H100 / `37.91%` B200 zero-latency decode cut at $B=8$) | Decode power slack without TTFT regression |

**Cross-Wave Synergy:** MLA's `3.56×–4.66×` KV compression multiplies directly into both `disaggregated-pd-routing` (turning 100G RoCEv2 KV transfer from blocking bottleneck into `7.7×` pipelined goodput) and `context-parallel-ring-attn` (collapsing $(L/\text{CP})^*$ to `389` tokens so Pure Zig-Zag Ring stays `100%` compute-bound across `L=32K..1M, CP=4..64`).

---

### Stack 5: 100K-GPU Fault-Tolerant Low-Precision Frontier Training Stack
**Components:** `fp8-fp4-microscaling-formats` (NVFP4 E4M3-B16 / MXFP4+Hadamard-32 + MXFP8-E4M3 grads) $\times$ `activation-checkpointing-dp` (Hybrid Selective+Offload DP) $\times$ `async-checkpoint-recovery` (Elastic Hot-Spare + In-Mem P2P + Cold PFS) $\times$ `moe-ep-alltoall-overlap` (Aux-Loss-Free Bias + Node-Limited Routing + EPLB) $\times$ `diloco-demo-comms` (Hierarchical DeMo + DiLoCo-INT8)

| Training Axis | Winning Primitive | Verified Gain | Guardrail |
| :--- | :--- | :--- | :--- |
| **Microscaling Precision** | NVFP4 (`E4M3`, $B=16$) or MXFP4 + Hadamard-32 + MXFP8-E4M3 grads | **`+6.30 dB`** NVFP4 vs raw MXFP4 on `12σ` outliers (`+4.85 dB` via Had-32); `0.0 dB` phase ripple; **`0.0%`** MXFP8-E4M3 grad underflow | Never use tensor-wise FP8-E4M3 or NVFP4 on wide-range grads (`30.6%–35.4%` underflow; see **C9**) |
| **Activation Memory** | Hybrid Selective-Recompute + Async-Offload DP | **`0.0%–0.3%`** overhead (7B/128K H100 `60 GB`, 70B/128K B200 C2C `140 GB`) vs **`32.01%–32.49%`** full ckpt (`0` DP vs brute-force mismatches) | Avoid sync PCIe-5 full offload (`2.54×–2.93×` slowdown) |
| **Fault Tolerance (100K GPUs)** | Elastic `0.50%–0.75%` Hot-Spare + In-Mem P2P + Cold PFS + 3-Step Straggler Eviction | **`92.66%`** 30-day ETTR at 100K GPUs (**`2.86×`** Sync PFS `32.43%`, **`+30.85 pp`** over bare P2P), Weibull-invariant (`<0.30 pp`) | Keep Cold PFS tier (without it P2P collapses to `1.44%` under 3% rack faults); enable hot spares at $\ge 8\text{K}$ GPUs |
| **MoE & WAN Comms** | Aux-Loss-Free Dynamic Bias + Node-Limited Routing + Hier. DeMo/DiLoCo-INT8 | MoE imbalance **`3.67× -> 1.27×`** (`0%` drops, `0.0` grad interference); **`-30.1%` to `-46.5%`** RDMA nodes; **`387.8×–711.1×`** WAN comm cut (**`21.12×`** 10 Gbps WAN speedup) | Enforce `M_nodes` routing cap and error feedback on DCT/INT8 compression |

---

### Stack 6: Tokenizer-Free Data-Optimal Distillation Stack
**Components:** `byte-latent-tokenizer-lab` (Guarded Monotonic BLT) $\times$ `distill-onpolicy-logit-lab` (On-Policy GKD JSD-0.5 + Exact Bucketed Top-K $K=64$) $\times$ `data-mixing-scaling-laws` (RegMix + Muennighoff Epoch Budget + Anchored Synthetic Mixing)

- **Compute & Token Efficiency:** Guarded BLT cuts 70B FLOPs by **`1.446×`** (prose, $p=6$) to **`1.937×`** (code, $p=8$) and KV cache by **`1.396×–1.847×`** while achieving **`100%`** character visibility and digit alignment (`0` byte roundtrip mismatches).
- **Data Mixing & Epoch Discipline:** RegMix delivers **`1.57×–1.61×`** token efficiency vs proportional mixing (`0.0028–0.0039` nats regret) while respecting Muennighoff's quality crossover (`<=4.37` marginal / `8.01` total epochs at `q=80%`) and `>=20%–25%` real-data anchoring (`0.7474` vs `0.1131` variance retention at $G=20$).
- **On-Policy Sparse Distillation:** GKD (`JSD 0.5, λ=0.5`) slashes autoregressive rollout drift **`1.916 -> 0.764`** and off-manifold rate **`7.08% -> 0.89%`** (`97.92%` valid sequences), while Exact Bucketed Top-K (`K=64`) achieves **`0.0` gradient error**, **`664.5×`** logit storage compression (`256 PB -> 386 TB` at 1T tokens), and **`33.2%–82.0%`** distillation cost savings for multi-epoch runs ($E \ge 1.09$).

---

### Stack 7: Adaptive Test-Time Reasoning & Speculative Acceleration Stack
**Components:** `speculative-tree-medusa-eagle` (Batch-Adaptive Dynamic EAGLE-3 Tree) $\times$ `ttc-budget-forcing-lab` (Difficulty-Adaptive Allocator + PRM Beam 4×4) $\times$ `latent-reasoning-coconut` (RMSNorm+Residual Curriculum COCONUT / Hybrid-P2) $\times$ `ssm-hybrid-state-routing` (Jamba 12.5% / Zamba Shared-KV Hybrid)

- **Batch-Adaptive Speculative Decode:** Dynamic EAGLE-3 hits **`4.99×`** ($B=1, N=64$), **`3.63×`** ($B=16, N=16$), and **`2.26×`** ($B=64, N=4$) on H100 FP8 (`+16.97%` over static Sequoia on bimodal prompts; `7.22e-17` multi-step TVD), staying strictly below the batch crossover $B^*(N)$.
- **Difficulty-Adaptive TTC:** Adaptive allocation cuts FLOPs **`6.15×`** vs uniform Maj@16 (`98.26%` vs `72.02%` at Maj@8 budget) and **`10.17×`** vs uniform PRM-WT32, while PRM Beam 4×4 reaches **`98.76%`** hard-tier accuracy at **`2.55×`** KV savings.
- **Latent & Hybrid-State Compression:** Curriculum COCONUT achieves **`2.05×`** step compression and **`8.2×`** LM-head reduction on graph search (`100%` accuracy vs `60%` greedy CoT) when stabilized with RMSNorm+Residual (`49.56` effective rank at $K=32$), while Jamba `12.5%` / Zamba hybrids preserve **`1.0`** NIAH recall at $L=8192, N=64$ with constant-state SSM layers for the remaining `87.5%`.

---

### Stack 8: Multimodal & Real-Time Streaming Generation Stack
**Components:** `diffusion-caching-step-distill` (ReFlow-2 + Curvature-Protected TaylorSeer) $\times$ `speech-codec-streaming-lab` (Mimi 12.5 Hz Split Semantic-Acoustic RVQ + Depth Transformer) $\times$ `vlm-token-pruning-lab` (HF-Anchor + Reversible ViT-Offload) $\times$ `rabitq-seismic-retrieval` (RaBitQ 1b/4b + Seismic)

- **Diffusion Serving:** ReFlow-2 (`3.67×` trajectory curvature cut) + TaylorSeer (`M=2, N=2`) reaches **`6.23×`** speedup at 8 NFE; training-free Curvature-Protected TaylorSeer (`M=2, N=6`) yields **`2.48×–3.79×`** speedup with **`3.04×–4.59×`** lower FID proxy than TeaCache.
- **Full-Duplex Speech:** Mimi 12.5 Hz (`Q=8, 1.10 kbps`) + Depth Transformer cuts temporal KV cache **`54.0×`** vs flattened 75 Hz × 9 (`93.75` vs `5,062.5 MiB/min`, `43.69 min` in 32K context), sustains **`RTF=0.221`**, passes the 200–300 ms duplex SLO (`p95=171.7 ms` at $\tau=0$, `251.7 ms` at $\tau=1$; or `131.7 ms` at 25 Hz), and preserves **`96.0%`** RVQ-1 phoneme probe accuracy.
- **VLM & Vector Retrieval:** Reversible HF-Anchor VLM pruning cuts 48×48 prefill FLOPs **`88.1%`** (`8.40×`) and HBM KV **`89.8%`** (`9.8×`) at `R=10%` with **`100%`** Turn-1 OCR and Turn-2 background needle survival; RaBitQ delivers **`28.44×`** 1-bit compression with unbiased inner-product bounds (`7.14×` RMSE cut at 4-bit).

---

### Stack 9: Edge Sub-Byte, Structured Linear & Sketching Stack
**Components:** `tmac-lut-gemv-kernel` (T-MAC SIMD LUT GEMV) $\times$ `structured-linear-monarch` (SRAM-Fused End-to-End Monarch) $\times$ `wafer-sram-dataflow-sim` (Pinned Wafer-SRAM) $\times$ `randomized-sketching-svd` (Warm-Start HMT $q=1\text{--}2$ / SRHT)

- **Regime-Partitioned Linear Acceleration:** T-MAC LUT GEMV dominates CPU edge $B=1\text{--}3$ (**`13.17×`** 1-bit / **`5.82×`** 1.58-bit vs dequant-FMA, **`40.63×–54.43×`** vs FP32 SIMD, `0` int error). SRAM-fused end-to-end Monarch dominates large-$N$ GPU layers (**`4.81×`** at $N=4096$, **`24.8×`** at $N=16384$ on H100). Pinned Wafer-SRAM dominates ultra-low-latency $B=1, L=1\text{K}$ (**`2,486.2 tok/s`** on 3 WSE-3 wafers; **`500.7 tok/s`** on 385 Groq chips). Warm-Start HMT ($q=1$) accelerates GaLore subspace updates **`4.02×`** (`0.5078` vs `0.5189` exact alignment) and reaches `1.0008×` spectral excess on slow-decay KV caches at $q=2, p=16$.

---

## 2. Newly Identified Destructive Interferences & Collision Guardrails (C6–C13)

| ID | Colliding Labs / Regimes | Severity | Exact Quantitative Mechanism | Safe Architectural Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **C6** | `tmac-lut-gemv-kernel` × `wafer-sram-dataflow-sim` × `structured-linear-monarch` | **HIGH** | **Three-way regime wall:** (1) T-MAC LUTs overflow 48 KiB L1d past $B=1$ (`split_i16`) / $B=3$ (`fast_i8`) and lose to AMX/H100 TC past **`B* = 2–3`** (and VNNI at $B=32$: `1.35×–1.78×` slower). (2) Wafer-SRAM capex/GB is **`193.9×–371.0×`** B200 HBM (`86.2×` cost blowup on 70B $B=64, L=32\text{K}$; WSE-3 off-wafer MemX/PCIe-5 degrades **`147.4×–2,741.9×`**). (3) Post-hoc Monarch on dense pretrained weights suffers **`88.65%`** Frobenius error, and unfused Monarch regresses below `N=2688` (H100) / `3840` (B200). | Partition strictly by regime: T-MAC for CPU $B \le 3$; B200 HBM + FP4/FP8 for batched/long-context ($B \ge 1$ cost-optimal, $B \ge 7\text{--}34$ power-optimal); Wafer-SRAM strictly for pinned $B=1\text{--}6, L \le 1\text{K}$ latency-critical streams; Monarch only when trained end-to-end with SRAM fusion at $N \ge 1024$. |
| **C7** | `diffusion-caching-step-distill` (TaylorSeer / TeaCache × 4-Step Distilled Flows) | **HIGH** | Applying TeaCache to 4-step consistency-distilled flows yields **`0` skips** at safe thresholds ($\delta=0.05$) or **`13.0×` worse FID proxy** than native 2-step distillation ($\delta=0.45$). Unaligned BF16 high-order Taylor (`M=4, N=5`) amplifies finite-difference rounding error **`297×`** (`1.79×` worse L2 than `M=1`). | Never stack feature caching on $\le 4$-step distilled models (use native 2-step distillation instead). Pair TaylorSeer (`M<=2`, curvature-protected) only with $\ge 12$-step rectified flows (`ReFlow-2` 12-step $\to$ 8 NFE, `6.23×`) or 50-step ODEs. |
| **C8** | `speech-codec-streaming-lab` (Flattened AR / Linear Delay / Non-Causal Codec × Duplex SLO) | **HIGH** | Flattened 75 Hz × 9 AR (`675 tok/s`) inflates KV **`54.0×`** (`5,062.5 MiB/min`, 32K full in `48.5 s`) and saturates H100 at **`RTF=4.488`** (`p95=16,716.7 ms`). MusicGen linear delay at 12.5 Hz adds **`560.0 ms`** (`p95=727.3 ms`), and non-causal encoder/vocoder lookahead `160 ms` pushes Mimi to **`p95=411.7 ms`**, violating the 300 ms duplex SLO. | Enforce causal $\le 12.5\text{–}25\text{ Hz}$ Split Semantic-Acoustic RVQ + Depth Transformer (`p95=131.7–251.7 ms`, `RTF<=0.443`), retain semantic distillation + EMA dead-code expiry (`96.0%` vs `20.0%` phoneme probe), and avoid `<1 kbps` (`Q=4`) on overlapping non-speech (`-20.26 dB` SI-SDR). |
| **C9** | `fp8-fp4-microscaling-formats` × `async-checkpoint-recovery` × `activation-checkpointing-dp` | **HIGH** | Tensor-wise FP8-E4M3 and NVFP4 (`E4M3`, $B=16$) suffer **`35.39%` / `30.57%`** gradient underflow (`63.33%` / `49.63%` small-row underflow). Every-step PFS checkpointing ($\tau=4\text{ s} < t_{\text{flush}}$) collapses 16K-GPU ETTR to **`2.16%`** (`42.4×` slowdown), non-CoW async D2H tears **`75%` of layers** (`max_abs_err=0.2688`), and sync PCIe-5 offload slows training **`2.54×–2.93×`**. | Keep wide-dynamic-range gradients in **MXFP8-E4M3 ($B=32$, `0.0%` underflow)** or FP8-E5M2 (`0.0076%`); enforce atomic CoW double-buffering + throttled $\tau \ge t_{\text{flush}}$ with a Cold PFS tier; use Hybrid DP selective recompute + async offload (`0.0%–0.3%` overhead). |
| **C10** | `byte-latent-tokenizer-lab` × `distill-onpolicy-logit-lab` × `data-mixing-scaling-laws` | **HIGH** | Unbounded global-threshold BLT collapses on high-entropy streams (Base64/hex/JSON: `1.12–1.21 B/patch` $\implies$ **`4.78×` FLOP / `8.44×` decode slowdown**). Naive Top-K distillation without a tail bucket wipes tail mass (`0.0003` vs `0.3294`, `36.5×` worse true FKL `2.1492` vs `0.0589`). Uncalibrated DoReMi collapses onto noisy domains (`78.6%–80.7%` weight, `0.24×–0.28×` slowdown), and RegMix fails under emergent shifts (`-0.359` grad cosine). | Use **Guarded Monotonic BLT** (`3.33×` recovery on Base64), **Exact Bucketed Top-K** ($K=64$, `0.0` grad error), and **Calibrated RegMix** with `>=20%` real-data anchoring and periodic scale-up re-probing for emergent math/code domains. |
| **C11** | `mla-nsa-attention-lab` × `context-parallel-ring-attn` × `disaggregated-pd-routing` | **HIGH** | Coupled RoPE breaks MLA absorption (`1.0921` commutator error, `3.9892` logit error), and naive materialized MLA slows decode **`49.4×`** (`13.9×` vs GQA-8). Ulysses on GQA-8/MLA hits a hard ceiling past `CP > 8` (`2.25×–2.53×` slower at `CP=64`). Static PD 4:4/2:6 collapses to **`0.2%–17.1%` SLO** under diurnal RAG$\leftrightarrow$Reasoning swings (`[0.061, 0.936]`). | Mandate **Decoupled RoPE** + absorbed MLA (`8.33e-16` parity), use **Pure Zig-Zag Ring** for MLA (`70.0%` MFU) and **USP 2D Hybrid** for GQA-8 (`64.1%` MFU), and deploy **Dynamic PD / Mooncake** with layer-wise pipelining (`90.8%–98.6%` SLO). |
| **C12** | `speculative-tree-medusa-eagle` × `dvfs-energy-pareto` × `ttc-budget-forcing-lab` | **MEDIUM** | Static $N=64$ draft trees regress to **`0.73×–0.78×`** at $B=16\text{--}32$, and uncalibrated EAGLE (`T=2.8`) drops **`-55.35%`**. Static GPU power capping (`300W–350W` H100 / `500W` B200) collapses joint SLO to **`9.4%–15.6%`** (`2.09×` p99 TTFT), while DVFS raises SpecDec's energy break-even $\alpha^*$ from `0.605` to `0.709`. Blind s1 forcing on easy prompts ($r^*=0$) drops accuracy **`-60.43 pp`** at $r=8$. | Dynamically shrink tree budget $N(B)$ below $B^*(N)$ (`N=64` at $B\le 4$, `N=16` at $B=16$, `N=4` at $B\ge 64$); use phase/SLO-aware DVFS instead of static power caps; gate SpecDec energy break-even against DVFS-adjusted $\alpha^*$; replace blind s1 forcing with difficulty-adaptive TTC. |
| **C13** | `randomized-sketching-svd` × `latent-reasoning-coconut` × `ssm-hybrid-state-routing` | **MEDIUM** | Unpreconditioned CountSketch on needle KV caches hits **`72%` failure rate** (`0.731` birthday collision prob) and stale GaLore projections collapse alignment to **`0.0355`**. Unnormalized COCONUT recurrence explodes **`18.92×`** (rank `1.11`) and pure latent carry-chain collapses to **`8.5%`** at $K=32$. Pure SWA (`0.0`) and pure DeltaNet (`0.56`) fail $N=64$ multi-needle retrieval. | Precondition CountSketch with SRHT (`0.0` mean error) and warm-start GaLore HMT at $q=1$ (`4.02×` speedup); stabilize COCONUT with RMSNorm+Residual (`49.56` rank) and Hybrid-P2 explicit anchors (`100%` carry acc); keep $\ge 12.5\%$ global attention layers (Jamba/Zamba) for `1.0` NIAH recall. |

---

## 3. Extended Compatibility Matrix (Waves 4–8 Quick Reference)

| Combination | Verdict | Key Guardrail |
| :--- | :--- | :--- |
| `Absorbed MLA-NSA` + `Layer-Wise Pipelined Dynamic PD` + `MLA Zig-Zag Ring` + `SLO-DVFS` | **SYNERGISTIC** | Enforce Decoupled RoPE & `U=1` Zig-Zag Ring for MLA (`U=8` USP for GQA-8) |
| `NVFP4/MXFP4-Had32` + `MXFP8-E4M3 Grads` + `Hybrid-DP Ckpt` + `Elastic P2P+PFS` + `Aux-Free MoE` | **SYNERGISTIC** | Keep grads in MXFP8-E4M3 (`0%` UF), keep Cold PFS tier, enable hot spares $\ge 8\text{K}$ GPUs |
| `Guarded BLT` + `On-Policy GKD (JSD 0.5)` + `Bucketed Top-K (K=64)` + `Calibrated RegMix` | **SYNERGISTIC** | Guard BLT on high-entropy streams; keep tail bucket & $\ge 20\%$ real-data anchor |
| `Batch-Adaptive EAGLE-3` + `Adaptive TTC / PRM Beam 4×4` + `Jamba 12.5% Hybrid` | **SYNERGISTIC** | Shrink tree $N(B)$ below $B^*(N)$; avoid blind s1 forcing on easy prompts |
| `ReFlow-2 (12-step)` + `Curvature-Protected TaylorSeer (M=2, N=2)` | **SYNERGISTIC** | Never stack caching on $\le 4$-step distilled flows (**C7**) |
| `Mimi 12.5 Hz Split RVQ` + `Depth Transformer` + `Causal Codec (<=25 ms)` | **SYNERGISTIC** | Keep semantic distillation + EMA expiry; avoid flattened AR & linear delay (**C8**) |
| `T-MAC LUT` at $B \ge 4$ / `Wafer-SRAM` at $B=64, L=32\text{K}$ / `Post-Hoc Monarch` | **COLLISION (C6)** | L1d spill & TC crossover $B^*=2\text{--}3$; `86.2×` SRAM cost blowup; `88.65%` post-hoc error |
| `TeaCache` + `4-Step Distilled Flow` / `Unaligned BF16 Taylor M=4` | **COLLISION (C7)** | `13.0×` FID regression / `297×` noise amplification |
| `Flattened 75 Hz×9 AR` / `MusicGen Linear Delay` / `160 ms Non-Causal Lookahead` | **COLLISION (C8)** | `54.0×` KV blowup, `RTF=4.488`, `p95=412–16,717 ms` duplex SLO failure |
| `NVFP4/FP8-E4M3 Grads` / `Every-Step PFS` / `Non-CoW Async D2H` / `Sync PCIe-5 Offload` | **COLLISION (C9)** | `30.6%–35.4%` grad UF / `2.16%` ETTR / `75%` torn layers / `2.54×–2.93×` slowdown |
| `Unbounded BLT (Base64)` / `Naive Top-K (No Tail)` / `Uncalibrated DoReMi` | **COLLISION (C10)** | `4.78×–8.44×` slowdown / `36.5×` worse FKL / `0.24×–0.28×` noisy-domain collapse |
| `Coupled-RoPE MLA` / `Ulysses CP>8 (GQA-8/MLA)` / `Static PD 4:4` | **COLLISION (C11)** | `49.4×` unabsorbed slowdown / `2.25×–2.53×` CP loss / `0.2%–17.1%` diurnal SLO |
| `Static N=64 SpecTree (B>=16)` / `Static GPU Power Cap` / `Blind s1 Forcing` | **COLLISION (C12)** | `0.73×–0.78×` regression / `9.4%–15.6%` SLO / `-60.43 pp` easy-tier drop |
| `Unpreconditioned CountSketch` / `Unnormalized COCONUT` / `Pure SWA/DeltaNet` | **COLLISION (C13)** | `72%` needle failure / `18.92×` norm explosion / `0.0–0.56` multi-needle recall |
