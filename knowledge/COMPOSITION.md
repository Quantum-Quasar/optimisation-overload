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

# Cross-Problem Composition & Interference Addendum — Waves 9–12 (19 Labs, 15 Lean 4 Proof Suites)

> **Date:** 2026-12-18  
> **Verifier:** `verifier-wave-9-to-12` (`python3 verifier-wave-9-to-12/verify.py` audits every numerical invariant below directly against live Wave 9–12 `claim.json` contracts and verifies `verifier-wave-9-to-12/proofs.lean`).  
> **Scope:** Extends `knowledge/COMPOSITION.md` (Stacks 1–9, Collisions C1–C13 from Waves 1–8) with 5 newly verified cross-wave multiplicative stacks (**Stacks 10–14**) and 5 destructive resource/algorithmic collision guardrails (**C14–C18**) grounded in Waves 9–12.

---

## 1. Newly Verified Cross-Wave Multiplicative Stacks (Stacks 10–14)

### Stack 10: Persistent Kernel + KV-Tiering + Multi-Tenant LoRA Serving Stack
**Components:** `cuda-persistent-warp-spec` (`AdaStage-PingPong` + `L2-WaveSwizzle` + `setmaxnreg`) $\times$ `kv-tiering-cxl-nvme` (`Lookahead-CN-Belady` + `TierGate-KV`) $\times$ `lora-multi-tenant-serving` (`RankCoalesce-LoRA` + `CSF-Pin` + `Exact-SGMV-Ref`)

| Serving Stage | Winning Primitive | Verified Gain | Composition Axis |
| :--- | :--- | :--- | :--- |
| **Persistent GEMM & FA3 Kernels** | `AdaStage (S*)` + `L2-WaveSwizzle (W*)` + `setmaxnreg (40, 232)` + `AdaStage-PingPong FA3` | H100 FP16 $8192^3$ **`843.67 TFLOPS`** (**`3.458×`** vs non-persistent, `85.31%` peak; B200 **`1,960.07 TFLOPS`**, `3.017×`); H100 FP8 Causal 8K FA3 **`1,507.07 TFLOPS`** (**`2.814×`** vs FA2, `96.6%` SFU hidden) | SM occupancy, L2 DRAM traffic (`1.90×–2.76×` cut), SFU/TC overlap |
| **3-Tier KV Offload (HBM $\leftrightarrow$ CXL3/C2C $\leftrightarrow$ NVMe)** | `Lookahead-CN-Belady` + `TierGate-KV` ($p^*_{\text{reuse}}$ admission gate, `2 MB` coalesced blocks) | Cuts Gen5 NVMe writes **`-74.1%`** Zipf H100 (`202.33 -> 52.34 GB`), **`-97.5%`** 64K–256K RAG (`170.62 -> 4.19 GB`), **`-100.0%`** zero-reuse; cuts p99 ITL **`-9.3%`** (Zipf H100) to **`-32.7%`** (RAG H100 `34.40 -> 23.14 ms`) and beats clairvoyant reactive Belady-MIN on mean TTFT (`934.72` vs `944.98 ms`) | Long-context KV capacity, async prefetch hiding, SSD endurance |
| **Multi-Tenant Mixed-Rank LoRA** | `RankCoalesce-LoRA` (bounded slack $\delta_{\max}=10\text{--}15\text{ ms}$) + `CSF-Pin` + `Exact-SGMV-Ref` | **`1.69×`** over S-LoRA / **`2.00×`** over Punica on H100 Llama-3-8B (`1,824.0` vs `1,080.6` vs `910.0 tok/s`, $A=1000$, Zipf $s=1.2$); **`1.62×`** / **`1.85×`** on B200 70B (`449.5 tok/s`, `100.0%` TTFT SLO, `5.884e-15` FP64 parity); **`17.0×`** fewer PCIe swaps on $W=C+1$ overflow | Adapter HBM hit rate (`+15.4 pp`), zero-padding elimination (`3.37×–8.00×`) |

**Cross-Wave Synergy:** `AdaStage-PingPong` accelerates base-model GEMM/attention compute inside each decode step, `TierGate-KV + Lookahead-CN-Belady` keeps 64K–256K KV traffic off the critical path via `2 MB` async prefetching without saturating PCIe/NVMe write bandwidth, and `RankCoalesce-LoRA + CSF-Pin` shares the remaining PCIe/HBM adapter budget with `0` OOM across $A=1000\text{--}5000$ adapters—provided `S <= S_max` (`<=228 KB` SMEM), `delta_max` is bounded (see **C16**), and `256 KB–2 MB` KV block coalescing is enforced.

---

### Stack 11: Multi-Node FSDP/MoE Training Stack
**Components:** `zero-fsdp-comm-overlap` (`TopoHSDP-Q` + `OptBucket-FSDP`) $\times$ `quantized-comm-collectives` (`HR-EF-AllReduce` + `Asym-Q-A2A-Outlier`) $\times$ `optimal-transport-routing` (`DM-Sinkhorn-MoE` + `EA-LogSinkhorn`)

| Training Axis | Winning Primitive | Verified Gain | Guardrail |
| :--- | :--- | :--- | :--- |
| **FSDP Sharding & Bucketing** | `TopoHSDP-Q` + `OptBucket-FSDP` (exact $\alpha\text{--}\beta$ optimal $B^*$) | **`48.75%` MFU** (compute ceiling with AC) on 70B H100 `N=512..2048` (**`2.84×–2.88×`** vs global ZeRO-3 `16.94%–17.18%`) and 405B B200 `N=128..2048` (**`3.29×–3.44×`** vs ZeRO-3, `0` OOM); `OptBucket-FSDP` adds **`1.083×–1.152×`** over 25 MiB PyTorch default (`9.52×–14.42×` over `0.25 MiB`) | Never deploy `hpZ` when HBM headroom `<10%` (immediate OOM); keep `M > M*` |
| **Quantized Inter-Node Collectives** | `HR-EF-AllReduce` (1-round Hadamard+EF INT4/FP8) + `Asym-Q-A2A` (`INT4-Had` dispatch + `FP8-E5M2+1%BF16` combine) | `HR-EF-AllReduce`: **`3.77×`** IB traffic cut, **`1.50×–1.61×`** faster than `Hier-2D-BF16` (**`7.71×–8.59×`** vs `Ring-BF16` at `256 MB`), **`266×–2080×`** lower MSE than Hop-Ring-INT4 (`30.01–38.82 dB` SNR, `1.07e-14` EF conservation). `Asym-Q-A2A`: **`2.54×`** MoE A2A traffic cut (**`2.02×`** faster at `P=64, 32 MB`), **`+7.05 dB`** BulkSNR vs `INT4-Sym` | Gate quantization strictly to `M > M* = 3.42–4.47 MB` (use SHARP+NVSHMEM-BF16 for tiny `64 KB` msgs: `3.21×` faster); never drop EF or use Hop-Ring-INT4 (**C15**) |
| **MoE Load Balancing** | `DM-Sinkhorn-MoE` ($T=1\text{--}2$ dual-momentum amortized) + `EA-LogSinkhorn` | Cuts Zipf($s=1.2$) imbalance **`12.544× -> 1.306×`** ($T=1$, `0.0%` drops, `0.000` grad conflict), **`2.42×–5.84×`** (H100) / **`3.23×–6.63×`** (B200) end-to-end MoE speedup over Cold $T=20$ across `EP=8..64`; **`0.00%`** causal leakage in $B=1$ decode (`1.312×` imbalance, `0` Sinkhorn iters/tok) | Never run Cold $T=20$ Sinkhorn over multi-node RDMA (`6.18×–9.32×` slower, `>90%` $\alpha$-bound) or linear-domain Sinkhorn at $\varepsilon \le 0.10$ (`100%` NaN) |

---

### Stack 12: Subquadratic Long-Context & Matmul Frontier Stack
**Components:** `subquadratic-kernel-attn` (`SA-FMM-Attn` + Log-Space Causal Prefix-Sum) $\times$ `fast-matmul-practical-crossover` (`SS-Strassen-TC` + `LW-Winograd-TC`) $\times$ `mla-nsa-attention-lab` (`RoPE-Bound-NSA` + `AdaGroup-MLA-NSA` + 2-Stage Tiled Fusion)

- **Long-Context Sparse/Subquadratic Attention:** `SA-FMM-Attn` achieves **`0.088%–0.295%`** relative L2 error and **`100.0%`** deterministic 1-token NIAH recall across $\beta \in \{1, 4, 8, 12\}$ while evaluating `1.86%–3.12%` of keys, beating FlashAttention-3 past $L^*=3,859$ (H100) / $3,747$ (B200) by **`16.98×–17.49×`** at 64K and **`67.93×–69.97×`** at 256K. Paired with `RoPE-Bound-NSA` (`1.00` recall across $B=16\text{..}256$ at `0.531 B/tok` = `0.0461%` metadata overhead, eliminating MeanPool's `98.2%–99.4%` Dirichlet cancellation) and `AdaGroup-MLA-NSA` (`26.1%–54.5%` fewer HBM block reads at `1.00` multi-needle recall; `39.90×–47.92×` 2-stage fused speedup at `116.0 regs/thread`, `0 B` spill), long-context prefill and decode stay exact on needles without blowing up HBM or registers.
- **Large Compute-Bound Square GEMM Frontier:** For large compute-bound BF16/FP16 prefill/training GEMMs past $N^*(1)=11,712\text{--}13,312$ (H100 FP16) / $12,864\text{--}14,272$ (B200 FP16), `SS-Strassen-TC` (diagonal equilibration + FP32 add-tree) holds $\le 1.03\times$ BF16 TC-GEMM error even on $\pm 12\sigma$ outliers and $10^4\times$ block imbalance (`1.027×` at 16K $k=1$, `1.130×` at 32K $k=2$), while `LW-Winograd-TC` cuts workspace **`3.50×`** (`<(2/3)N^2`) and HBM add traffic **`52.6%`** (`1.043×` at 16K, `1.140×` at 32K). Strictly disable Strassen/Winograd on rectangular decode shapes ($M \le 256$, where it regresses `3.8×–4.6×`) and FP8 below $N^*=37\text{K}$.

---

### Stack 13: Second-Order + 2:4 Sparse Training Stack
**Components:** `second-order-kfac-shampoo` (`AdaFreq-SOAP` + `SR-CN-FP32` + `WS-NS-Inv` + Block-1024 Kronecker) $\times$ `sparse-training-rigl-24` (`ExactT24-HystSTE` / `DD-T24` Curriculum)

| Training Axis | Winning Primitive | Verified Gain | Guardrail |
| :--- | :--- | :--- | :--- |
| **Adaptive Second-Order Preconditioning** | `AdaFreq-SOAP` (zero-GEMM $O(d^2)$ drift check) + `SR-CN-FP32` + Block-1024 Kronecker | On $\kappa=10^5$ curvature phase shifts: **`3.063e-02`** loss with **2** `eigh` refreshes (**`6.51×`** cheaper than SOAP $T=1$, **`6.09×`** better loss than stale $T=250$); `3.43×` lower MLP loss than AdamW; Block-1024 cuts $d=8192$ state **`18.67×`** (`672 -> 36 GB`) and refresh time **`490.67×`** (`1,744.6 -> 3.56 s`) | Keep Coupled Newton $p=4$ strictly in **FP32** (`SR-CN-FP32`, never BF16; see **C14**) and never use non-commuting $p=4$ warm starts (`9.9%–17.7%` wrong-operator error) |
| **Transposable 2:4 Sparse GEMMs** | `ExactT24-HystSTE` (exact 90-pattern solver + EMA hysteresis + calibrated SR-STE + support lock) or `DD-T24` (20% dense warmup) | `ExactT24-HystSTE`: **`-40.8%`** val loss vs un-damped Exact T24 (`0.08445` vs `0.14271`), **`68.9×`** fewer mask flips (`7.263% -> 0.105%`, `0.000%` late), **`0`** dead blocks, **`1.349×`** H100 / **`1.350×`** B200 net 3-GEMM speedup (`DD-T24`: `0.07668` loss, `1.261×` speedup) | Never use greedy T24 (`15.89%` deadlocks) or un-damped STE (`7.263%` thrashing; see **C17**); never use unstructured RigL (`0.118×–0.553×` slower on H100/B200) |

**Cross-Wave Synergy:** `ExactT24-HystSTE`'s support-locked hysteresis (`0.000%` late mask flips) stabilizes the effective weight subspace so `AdaFreq-SOAP`'s Kronecker eigenbasis remains aligned with minimal refreshes, while `AdaFreq-SOAP`'s `O(d^2)` drift trigger automatically refreshes curvature immediately across the `DD-T24` dense$\to$sparse transition (at 20% steps) where fixed $T_{\text{inv}}=250$ would lag.

---

### Stack 14: Production Agentic & Multimodal Pipeline Stack
**Components:** `tool-graph-parallel-sched` (`CP-HEFT` + Calibrated Semantic Cache $\theta=0.92$ + Retry Budget $b=0.15$ + p95 Hedging) $\times$ `fsm-cfg-constrained-overhead` (`XGrammar Async` + Grammar-Pruned SpecDec + Fast-Forward) $\times$ `multi-agent-routing-cascades` (`Split-CRC 3T Cascade` / `Hybrid 2T`) $\times$ `vlm-token-pruning-lab` (`ST-Submod-VLM` + `Rev-Delta-Paging`)

- **Parallel Tool-DAG & Tail Control:** `CP-HEFT` cuts asymmetric fan-out makespan **`1.60×`** vs sequential (`1.20×` end-to-end / `1.333×` tool-stage vs FIFO); calibrated semantic caching ($\theta=0.92$) yields **`2.80×`** effective DAG speedup (`5.66×` tool mean, `1.5%` DAG error); strict retry budget ($b=0.15, u_{\max}=0.8625 < 1$) + circuit breaker preserves **`73.2%`** post-overload goodput vs **`1.0%–2.5%`** metastable storm collapse; p95 hedging cuts p99 **`2.13×`** at `5.13%` extra load.
- **Zero-Overhead Structured Output:** `XGrammar Async` cuts 128K JSON mask latency **`93.2×`** (`41.68` vs `3,882.8 µs`, `0` bit mismatches across `19.37M` bits) with **`0.0%`** exposed H100 $B=1$ overhead (`7.07×` adaptive cache compression); paired with grammar-pruned SpecDec ($K=8$) + fast-forward decoding (`58.5%` fewer steps on nested JSON), total structured decode accelerates **`7.01×`**.
- **Risk-Controlled Model Cascades:** `Split-CRC` 3-tier cascades cut frontier inference cost **`3.99×`** (`5.91×` unconstrained 3T at `94.54%` acc vs `94.55%` 400B) while holding exact finite-sample risk $\le \alpha=0.05$ (`0.0494` ID, `0.0491` OOD after recalibration); latency-tight workloads (`18s` p99 SLO) use `Hybrid 2T` (`15.93 s` p99, `-7.93%` vs Cascade-2T, `2.76×` cost cut).
- **Streaming Multimodal Front-End:** `ST-Submod-VLM + Rev-Delta-Paging` prunes **`95%`** of visual tokens ($R=5\%$) across 16–64 frame video / 32-page document streams (`95.3%–97.1%` prefill FLOPs cut = **`21.2×–34.4×`** speedup, `95.0%` HBM KV cut, **`621.6×`** INT8 host RAM cut vs full LLM KV offload) with **`100.0%`** Turn-1 transient 1-frame OCR survival, **`100.0%`** Turn-2 background survival (`2.64 ms` rehydration), and **`0.00`-patch** spatial blur.

---

## 2. Newly Identified Destructive Interferences & Collision Guardrails (C14–C18)

| ID | Colliding Labs / Regimes | Severity | Exact Quantitative Mechanism | Safe Architectural Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **C14** | `second-order-kfac-shampoo` × `fast-matmul-practical-crossover` / `mxfp4-hadamard-training` (`BF16 Coupled-Newton + Outlier/Low-Precision Instability`) | **HIGH** | IEEE-754 BF16 Coupled Newton-Schulz ($p=4$, $\varepsilon=10^{-6}$) fails `1e-3` tolerance at all $\kappa \ge 10$ and catastrophically diverges/oscillates at $\kappa \ge 10^4$ (**`rel_err = 8.009`** at $\kappa=10^4$, `2.05` at $\kappa=10^6$). Stacking BF16/low-precision matmul without equilibration compounds Bini–Lotti cancellation (**`207.4×`** p99 error on $\pm 12\sigma$ outliers and **`7,062.4×`** on $10^4\times$ block imbalance in naive BF16 Winograd $k=3$). | Run Coupled Newton $p=4$ strictly in **FP32** with spectral-radius scaling (`SR-CN-FP32`: `8.7e-06` err at $\kappa=10^4$); mandate diagonal equilibration + FP32 add-tree (`SS-Strassen-TC`) or online Hadamard rotation whenever $\pm 12\sigma$ outliers are present. |
| **C15** | `quantized-comm-collectives` × `zero-fsdp-comm-overlap` (`Ring-INT4 Hop-by-Hop + No-EF AllReduce Stall`) | **HIGH** | Hop-by-hop re-quantized Ring-INT4 across $P \ge 32$ ranks performs $P-1$ sequential quantizations, amplifying variance $\ge 31\times$ and collapsing SNR to **`5.64–6.00 dB`** (**`266×–2080×`** worse MSE than `HR-EF-AllReduce`; naive INT4 ReduceScatter hits `RelMSE = 0.924–1.324`, SNR `-1.22 dB`). Dropping error feedback causes complete convergence stall (**`97.1%`** initial loss retained, **`44.7×`** worse than `HR-EF-INT4`), while symmetric INT4 MoE combine collapses bulk SNR to **`8.71 dB`**. | Enforce 1-round hierarchical **`HR-EF-AllReduce`** (`30.01–38.82 dB` SNR, `1.07e-14` EF conservation), **`Asym-Q-A2A`** (`+7.05 dB` BulkSNR), and FP32-accumulated hierarchical INT8 (`RelMSE <= 1.4e-5`); gate quantized collectives strictly above $M^*=3.42\text{--}4.47\text{ MB}$. |
| **C16** | `lora-multi-tenant-serving` × `kv-tiering-cxl-nvme` (`Unbounded Affinity LoRA + Flat Zipf s=0.0 / Blocking NVMe TTFT & ITL Blowup`) | **HIGH** | Strict adapter-affinity batching with unbounded wait slack collapses on flat traffic (Zipf $s=0.0, A=1000$), blowing up p99 TTFT **`38.5×`** to **`5,772.7 ms`** (`0.9%` attainment at `500 ms` SLO). Simultaneously, naive LRU adapter eviction collapses to **`0.0%`** hit rate at $W=C+1$, and synchronous blocking NVMe KV fetch blows up p99 ITL **`10.66×`** to **`253.11 ms`** (`0.0%` attainment at `50 ms` SLO) while 4 KB uncoalesced reads lose **`11.39×`** RAID0 bandwidth. | Enforce bounded slack $\delta_{\max}=10\text{--}15\text{ ms}$ (`RankCoalesce-LoRA`: `149.9 ms` p99 TTFT, `100.0%` SLO) + `CSF-Pin` (`94.12%` hit rate at $W=C+1$), paired with async `Lookahead-CN-Belady` + `TierGate-KV` on `256 KB–2 MB` coalesced blocks. |
| **C17** | `sparse-training-rigl-24` × `cuda-persistent-warp-spec` (`Naive Greedy T24 + Un-damped STE Thrashing + SMEM/Reg Over-Allocation`) | **HIGH** | Naive greedy transposable 2:4 deadlocks at $7<8$ nonzeros on **`15.89%`** of Gaussian $4\times 4$ blocks (`12,586` dead blocks, `0%` hardware-valid steps), while un-damped STE thrashes **`7.263%`** of masks per step (`0.14271` val loss = `6.1×` dense) and forces per-step bidirectional repacking. On the kernel side, over-allocating ring stages $S=5 > S_{\max}=4$ overflows `228 KB` SMEM (`-46.2%` crash to `454.28 TFLOPS`) and omitting `setmaxnreg` degrades Hopper GEMM **`1.361×`**. | Mandate **`ExactT24-HystSTE`** (exact 90-pattern solver, `0` dead blocks, `68.9×` fewer flips, `1.349×–1.350×` net speedup) and **`AdaStage (S <= S_max)` + `setmaxnreg (40, 232)`** (`843.67 TFLOPS` H100). Never deploy unstructured RigL on H100/B200 (`0.118×–0.553×` slower). |
| **C18** | `tool-graph-parallel-sched` × `multi-agent-routing-cascades` × `fsm-cfg-constrained-overhead` (`Loose Semantic Cache + Uncalibrated OOD Cascade + Unconstrained SpecDec Compounding`) | **HIGH** | Loose semantic tool caching ($\theta=0.78$) suffers `23.3%` false-positive collisions that compound via $1-(1-\varepsilon)^6$ into **`78.0%`** silent cascading DAG errors (`1.30×` net slowdown). Stacking uncalibrated OOD cascades pushes error risk **`3.46×`** past $\alpha=0.05$ (`0.1732`, ECE `0.7967`), while blind unbudgeted retries lock into a metastable storm (`<=2.5%` goodput at $u^*=4.50$) and unconstrained speculative drafts under `99%–99.9%` grammar sparsity regress to **`0.65×–0.79×`**. | Gate semantic caching to $\theta \ge 0.92$ (`1.5%` DAG error), enforce **recalibrated `Split-CRC`** (`0.0491` OOD risk), strict **retry budget $b=0.15$** (`73.2%` post-overload goodput), and **grammar-pruned SpecDec + `XGrammar Async`** (`7.01×` speedup, `0` bit mismatches). |

---

## 3. Extended Compatibility Matrix (Waves 9–12 Quick Reference)

| Combination | Verdict | Key Guardrail |
| :--- | :--- | :--- |
| `AdaStage-PingPong` + `Lookahead-CN-Belady / TierGate-KV` + `RankCoalesce-LoRA / CSF-Pin` | **SYNERGISTIC** | Keep $S \le S_{\max}$, `256 KB–2 MB` KV chunks, and bounded slack $\delta_{\max} \le 15\text{ ms}$ (**C16**, **C17**) |
| `TopoHSDP-Q / OptBucket-FSDP` + `HR-EF-AllReduce` + `Asym-Q-A2A` + `DM-Sinkhorn-MoE` | **SYNERGISTIC** | Gate quantization to $M > M^*$, keep EF active, avoid Cold $T=20$ RDMA Sinkhorn (**C15**) |
| `SA-FMM-Attn` + `RoPE-Bound-NSA / AdaGroup-MLA` + `SS-Strassen-TC / LW-Winograd-TC` | **SYNERGISTIC** | Apply Strassen/Winograd only to square/near-square FP16/BF16 GEMMs $N \ge N^*(1)$; never on decode $M \le 256$ |
| `AdaFreq-SOAP (Block-1024)` + `SR-CN-FP32` + `ExactT24-HystSTE / DD-T24` | **SYNERGISTIC** | Keep Coupled Newton $p=4$ in FP32; lock T24 support with EMA hysteresis (**C14**, **C17**) |
| `CP-HEFT` + `XGrammar Async` + `Split-CRC 3T Cascade` + `ST-Submod-VLM + Rev-Delta-Paging` | **SYNERGISTIC** | Keep cache $\theta \ge 0.92$, retry budget $b=0.15$, recalibrated Split-CRC, grammar-pruned SpecDec (**C18**) |
| `BF16 Coupled-Newton p=4` + `Unequilibrated BF16 Winograd / ±12σ Outliers` | **COLLISION (C14)** | `rel_err = 8.009` divergence at $\kappa=10^4$; `207.4×–7,062.4×` p99 cancellation error |
| `Hop-Ring-INT4` + `No-EF AllReduce` + `Symmetric INT4 MoE Combine` | **COLLISION (C15)** | `5.64–6.00 dB` SNR (`266×–2080×` MSE), `97.1%` loss stall, `8.71 dB` combine BulkSNR |
| `Unbounded Affinity LoRA (s=0.0)` + `Naive LRU Adapter` + `Blocking / 4 KB NVMe KV` | **COLLISION (C16)** | `38.5×` TTFT blowup (`5,772.7 ms`), `0.0%` LRU hit rate, `253.11 ms` ITL (`0%` SLO) |
| `Naive Greedy T24` + `Un-damped STE` + `S > S_max SMEM` / `No setmaxnreg` | **COLLISION (C17)** | `15.89%` deadlocks, `7.263%` thrashing, `-46.2%` SMEM spill crash, `1.361×` reg spill |
| `Loose Semantic Cache (0.78)` + `Uncalibrated OOD Cascade` + `Unbudgeted Retries` + `Unconstrained SpecDec` | **COLLISION (C18)** | `78.0%` silent DAG errors, `0.1732` OOD risk, `<=2.5%` retry-storm goodput, `0.65×` SpecDec regression |

# Cross-Problem Composition & Interference Addendum v2 — Waves 15–23 (Stacks 15–22, Guardrails C19–C28)

> **Date:** 2026-12-18  
> **Solver & Quantitative Auditor:** `frontier-composition-solver-v2` (`python3 frontier-composition-solver-v2/verify.py` verifies `100%` exact MINLP Pareto parity vs. brute force across all 6 hardware tiers, `28/28` guardrails `C1–C28`, and pure Lean 4.36.0 proofs in `proofs.lean`).  
> **Scope:** Extends `knowledge/COMPOSITION.md` (Stacks 1–14, Collisions C1–C18 from Waves 1–12) without modifying shared registry files, adding **8 verified multiplicative stacks (`Stacks 15–22`)** and **10 formal Collision Guardrails (`C19–C28`)** grounded directly in the 45 verified labs across Waves 15–23.

---

## 1. Newly Verified Cross-Wave Multiplicative Stacks (Stacks 15–22)

### Stack 15: Blackwell TMEM Megakernel, Compiler Autotune & Sub-Byte Serving Stack
**Components:** `blackwell-tmem-megakernel` (`TMEM-MegaFuse` + `SpillFree-PartitionDP`) $\times$ `mlir-triton-autotune-search` (`HardwareCliff-ParetoPruner` + `FeasibleRoofline-BO`) $\times$ `dynamic-shape-ragged-compiler` (`SymGraph-RaggedDP` + `GuardBudget-SymJIT`) $\times$ `sparse-kv-paged-attention-v4` (`BuddySlab(64,8)`) $\times$ `fp6-int3-weight-dequant-lut` (`SplitPlane-BitPack` + `RooflineRD-Selector`) $\times$ `sub-1k-exact-sparse-attn` (`TC-RoPE-Multipole`)

| Serving Axis | Winning Primitive | Verified Gain | Composition Axis |
| :--- | :--- | :--- | :--- |
| **Blackwell Monolithic Fusion** | `TMEM-MegaFuse` (`256` TMEM cols, `<=128` regs, `AdaGrid`) + `SpillFree-PartitionDP` | B200 $B=1, L=32\text{K}$ **`136.93 µs`** (`0` spills, `1` launch): **`2.711×`** vs H100 4-way sub-MPK, **`12.851×`** vs H100 spilling mono MPK (`0.0 µs` DP gap) | SM100 TMEM offload & launch elimination |
| **Compiler & Ragged Graphs** | `FeasibleRoofline-BO` (`99.90%` oracle in 14 evals) + `SymGraph-RaggedDP` (`<=3` recompiles) | **`5,000×`** fewer autotune trials (`0.0%` cliff trials); cuts Pareto-HeavyTail padding `30.9% -> 2.1%–2.7%` (**`1.74×–3.19×`** vs Eager, `0` OOM) | Kernel schedule efficiency & ragged dispatch |
| **Paged KV & Sub-1K Sparse Attn** | `BuddySlab(64,8)` + `TC-RoPE-Multipole` ($64\times 64$ block-fused) | `80.9%–94.1%` HBM3e BW (`0.02%` zombie waste, `54.3%` reclaimed); FA3 crossover cut to **`L*=819`** B200 / `895` H100 (`73.2×–80.0×` at 64K, `100%` NIAH) | KV burst efficiency & subquadratic attention |
| **Sub-Byte Weight Dequant** | `SplitPlane-BitPack` FP6-E3M2 / `Had-INT3` + `RooflineRD-Selector` | **`88.0%`** HBM3e util (`1.29×–1.33×` vs FP8, `29.06 dB` SQNR on $\pm 12\sigma$); `Had-INT3` **`2.60×`** vs FP8 at $B=1$; auto-flips to Native FP8 TC past $B^*=104\text{--}109$ | Weight bandwidth & outlier-safe dequant |

---

### Stack 16: HBM4-PIM, CXL 3.1 Learned KV Fabric & Speculative Co-Opt Serving Stack
**Components:** `memory-centric-pim-hbm4-sim` (`RooflineDispatch-HBM4-PIM` + `BankTileStream-PIM`) $\times$ `cxl3-learned-kv-fabric` (`HazardPrefetch-CXL` + `CoherentPool-KV`) $\times$ `speculative-kv-compress-coopt` (`ExactSync-SpecKV` + `BitPlane-DualView`) $\times$ `causal-speculative-verification-tree` (`EntropyMorph-SpecTree` + `SpecBandit-Router`) $\times$ `heterogeneous-gpu-fleet-serving` (`HeteroPP-DP` + `HeteroPD-MILP-Flow`)

- **Memory-Centric Decode + CXL 3.1 Pooling:** `RooflineDispatch-HBM4-PIM` ($T_j \le 85^\circ\text{C}$, $B \le B^*(L)$) accelerates 70B FP16 decode **`3.86×`** over Rubin GPU (**`7.34×`** over B200, **`9.93×`** lower mJ/tok) while `HazardPrefetch-CXL` ($\rho_{\max} \le 0.72$) + `CoherentPool-KV` (`0.00 GB` BI coherency) slashes 1M-context mean TTFT **`-59.8%` to `-65.9%`** and p99 fabric stall **`-88.0%` to `-88.1%`** (`100%` sub-ms attainment).
- **Exact Speculative Tree & DualView KV:** `ExactSync-SpecKV + BitPlane-DualView` (`TVD = 2.45e-16`, `100%` NIAH) cuts HBM KV BW `49.3%–54.2%` and fits $B=64, L=128\text{K}$ in `488.4 GB` (`0` OOM), composing with `EntropyMorph-SpecTree + SpecBandit-Router` (**`5.37×–5.40×`** AR speedup at $B=1\text{--}8$, `3.86×` at $B=32$, `TVD <= 1.84e-16`).
- **Heterogeneous Fleet Economics:** `HeteroPP-DP` (**`4.45×`** over Uniform-PP on B200+H100+L40S) + `HeteroPD-MILP-Flow` cuts `$/1M` goodput **`-34.3%`** vs H100-only (`-26.6%` vs B200-only) at **`100.0%`** joint SLO.

---

### Stack 17: NVL72 120kW Liquid Thermal, NVLink-5 FP4 MoE, IBGDA & Confidential TEE Stack
**Components:** `cooling-liquid-thermal-throttling` (`ThermoMPC-NVL72` + `PhaseStagger-SlewGuard`) $\times$ `fp4-nvlink5-moe-alltoall` (`NVL72-FusedHad-A2A` + `RailAlign-NVL72-HierA2A`) $\times$ `zero-copy-rdma-gpudirect-async` (`CoalescedIBGDA-QP` + `AdaptRoute-RDMA`) $\times$ `zero-overhead-privacy-teellm` (`CoalescedPipe-TEE` + `Q-EncKV`) $\times$ `nvme-zns-cxl-checkpoint-tiering` (`ZoneSeg-CXL-ZNS` + `CXL-CoalesceRing`)

| Rack Axis | Winning Primitive | Verified Gain | Guardrail |
| :--- | :--- | :--- | :--- |
| **120 kW Liquid Thermal Control** | `ThermoMPC-NVL72` + `PhaseStagger-SlewGuard` ($G=6$) | **`0`** PROCHOT cascades (`231 -> 0`), **`0`** breaker trips (`<=119.75 kW`), **`6.152×`** lower $dP/dt$ ramp (`23.22 -> 3.77 kW/ms`), **`+17.63%`** TFLOPS/kW | Never run uncapped reactive PROCHOT (`2.50×` straggler) or delay-blind PID (**C25**) |
| **NVLink-5 FP4 MoE & IBGDA** | `NVL72-FusedHad-A2A` + `RailAlign-HierA2A` + `CoalescedIBGDA-QP` + `AdaptRoute-RDMA` | **`2.49×`** wire cut, **`32.35 dB`** Combine BulkSNR, **`3.07×–3.22×`** intra-rack / **`14.56×–22.41×`** cross-rack A2A speedup; **`6.61×–28.97×`** IBGDA p99 cut (`0` QP SRAM spills) | Gate codec to $M > M^*_{\text{NVL5}}$ and enforce warp-leader doorbell + CQ coalescing (**C23**) |
| **Confidential TEE & ZNS Tiering** | `CoalescedPipe-TEE` + `Q-EncKV` + `ZoneSeg-CXL-ZNS` + `CXL-CoalesceRing` | B200 NVLink-5 TEE overhead cut to **`+0.77%–1.63%`** (`3.63×` encrypted KV cut, `4/4` AEAD security); exact **`WAF = 1.000`**, `0` GC stalls, `<=14` open zones, **`52.8×–62.8×`** lower read p99 (`0.131 ms`), **`0.00 s`** GPU stall | Never use 4 KB uncoalesced TEE bounce (**C23**) or mixed-lifetime ZNS zones (**C24**) |

---

### Stack 18: 16K–64K Photonic OCS, FP4/SOAP-T24, SDC-Guarded & Spot/Carbon Training Stack
**Components:** `photonic-optical-interconnect-sim` (`ShadowOCS-TopoOpt` + `SyncSlot-CPO` + `FaultGuard-OCS`) $\times$ `fp4-hybrid-bwd-quant` (`DynaBias-HyScale-FP4`) $\times$ `soap-ddt24-codesign` (`SparsityAware-AdaSOAP-T24` + `Block1024-CoDesign-70B`) $\times$ `silent-data-corruption-sdc-guard` (`RandProj-FP32-ABFT` + `TileGuard`) $\times$ `spot-preemptible-training-mdp` (`CorrelatedSpot-MDP-Elastic` + `MultiAZ-CorrSpread`) $\times$ `energy-carbon-aware-fleet-sched` (`CarbonShift-HystOpt`) $\times$ `lean4-ieee754-fp-bounds`

- **Photonic Fabric & Fault Isolation:** `ShadowOCS-TopoOpt` matches 3-tier Electrical Fat-Tree `55.0%` MFU (`0.0 ms` exposed reconf stall) while cutting fabric energy **`11.9×–20.8×`** (`5.20` vs `108.0 pJ/bit`) and CapEx **`-90.4%`**; `FaultGuard-OCS` lifts 16K–64K ETTR to **`99.32%–99.83%`** (`0` job restarts/day).
- **FP4 Backward + Second-Order Sparse Co-Design:** `DynaBias-HyScale-FP4` eliminates backward gradient underflow (**`0.00%`** vs `42.63%` NVFP4, `+18.52 dB` small-row SQNR, `0` extra bits), composing with `SparsityAware-AdaSOAP-T24` (`Block-1024`: `18.54×` less Kronecker state, `0.000%` late flips, **`2.54×`** time-to-quality speedup over AdamW-Dense).
- **SDC Reliability, Spot MDP & Carbon Shifting:** `RandProj-FP32-ABFT` adds only **`0.1465%`** FLOP overhead (`682.7×` cheaper than DMR) with `100%` SDC detection and **`99.85%`** cluster goodput; `CorrelatedSpot-MDP-Elastic` cuts `$/useful-GPU-hr` **`3.05×`** (`-67.3%`, `99.98%` 30s drain success) and `CarbonShift-HystOpt` cuts operational carbon **`-39.77%`** (`1.0226×` offline oracle).

---

### Stack 19: Geo-WAN Byzantine DiLoCo, Online Curriculum & Inference-Optimal Scaling Stack
**Components:** `noniid-wan-diloco-byzantine` (`ByzGuard-SCAFFOLD-DiLoCo` / `GeoMed-Hadamard-DiLoCo`) $\times$ `synthetic-data-curriculum-bandits` (`Progress-D-UCB-AdaptiveFloor`) $\times$ `inference-optimal-chinchilla-v2` (`QuantAware-LifeOpt-Scale` + `Pareto-Regime-Router`) $\times$ `mechanistic-pruning-circuit-distill` (`CircuitGuard-WidthDepth-Prune` + `KVSync-EarlyExit` + On-Policy GKD)

- **Byzantine Geo-WAN Training:** `ByzGuard-SCAFFOLD-DiLoCo` / `GeoMed-Hadamard-DiLoCo` achieve **`752.9×`** WAN bandwidth reduction, **`100.0%`** WAN overlap across 1G/10G/40G (**`27.8×–31.1×`** speedup on 10G, **`262.5×–284.8×`** on 1G), and **`0%` divergence** under $f=2/8$ `100×` sign-flip/ALIE Byzantine workers + `15%` disconnects + `skew=0.75`.
- **Online Curriculum & Lifetime Scaling:** `Progress-D-UCB-AdaptiveFloor` delivers **`1.41×`** compute speedup over uniform mixing (`1.17×` over hindsight Static-RegMix-Oracle, `0.0000` forgetting, `0.62%` noise waste), while `QuantAware-LifeOpt-Scale` + `Pareto-Regime-Router` cuts lifetime USD/kWh **`6.75×–10.52×`** vs classical Chinchilla ($D/N=20$) and `CircuitGuard + KVSync-EarlyExit` adds **`3.40×–3.95×`** post-prune decode speedup at **`100%`** circuit accuracy.

---

### Stack 20: Async Post-Training, Self-Play RLVR, Alignment & Formal Theorem Proving Stack
**Components:** `async-rlvr-beyond-tau2` (`VTrace-KLTrust-RLVR` + `CoEvolve-EAGLE3`) $\times$ `verifier-free-selfplay-rlvr` (`ZoneOpt-SelfPlay-RLVR` + `DualAudit-Verifier-Gate`) $\times$ `preference-opt-dpo-ipo-grpo-math` (`LenNorm-RobustIPO-Anchor` / `Anchor-DrGRPO`) $\times$ `continual-lora-merging-catastrophe` (`OrthoMoE-LoRA`) $\times$ `formal-lean4-tactic-search-ttc` (`AsyncProof-PUCT-RAG` + `Subgoal-LogConcave-Allocator`)

- **High-Staleness Async RLVR + Self-Play:** `VTrace-KLTrust-RLVR` + `CoEvolve-EAGLE3` unlocks stable `95.5%` Pass@1 at $\tau \in \{4, 6, 8\}$ (`89.5%–93.1%` ESS, `96.1%–98.2%` util, **`6.50×–23.07×`** TTT speedup over Sync GRPO), paired with `ZoneOpt-SelfPlay-RLVR + DualAudit` ($m=6$: `73.0%–78.0%` OOD Pass@1, **`0.00%`** final reward-hack rate, `9.5×–9.6×` Hard OOD gain over static human data).
- **Noise-Robust Alignment, Continual Merging & Formal TTC:** `LenNorm-RobustIPO-Anchor` / `Anchor-DrGRPO` eliminates chosen-likelihood displacement (`8.2×–20×` lower KL, `0.84×` length vs DPO `3.32×`), `OrthoMoE-LoRA` preserves **`100.0%`** continual + base accuracy through $K=64$ tasks (`0.00%` forgetting), and `AsyncProof-PUCT-RAG + Subgoal-LogConcave-Allocator` hits **`100.0%`** Lean 4 portfolio Pass@Budget (**`11.91×`** Pass/GPU-sec vs sync baseline).

---

### Stack 21: Real-Time Embodied VLA, World-Model, 4DGS & Full-Duplex Multimodal Stack
**Components:** `vla-robotics-realtime-control` (`AsyncRTC-FlowVLA`) $\times$ `world-model-video-rollout-sim` (`AnchorLoop-WorldKV` + `DF-Anchor`) $\times$ `4d-gaussian-splat-neural-render` (`SpatioTemp-Tile4DGS`) $\times$ `audio-duplex-interrupt-bargein` (`DualStream-BargeGuard` + `ZeroCopy-KVRingSpec`) $\times$ `unified-byte-audio-vlm` (`OmniPatch-Router`) $\times$ `multimodal-rag-video-indexing` (`HierVideo-MUVERA-RaBitQ`)

- **Real-Time Control & Simulation:** `AsyncRTC-FlowVLA` achieves **`0.0%`** 200 Hz deadline misses (`p95 = 1.42 ms << 5 ms`), `0` jerk violations, and `2.41×–3.63×` lower tracking RMSE; `AnchorLoop-WorldKV + DF-Anchor` sustains **`36.73 FPS`** on B200 (`27.22 ms` p99, `100%` loop closure in `2.0 GiB` O(1) HBM); `SpatioTemp-Tile4DGS` cuts HBM traffic `3.50×–4.27×` (`4.32×–14.23×` FPS at `40.21 dB` PSNR).
- **Full-Duplex Multimodal Front-End:** `DualStream-BargeGuard + ZeroCopy-KVRingSpec` hits `p95 = 105.5 ms` silence / `140.58 ms` response (`0.00%` echo FPR, `0.75%` combined FPR, **`6.37×`** vs full-prefill rollback), `OmniPatch-Router` cuts shared-backbone FLOPs `7.54×–8.26×` (`174 ms` p95), and `HierVideo-MUVERA-RaBitQ` compresses 10-hour video indexes **`314.9×`** (`119.9 MB`, `99.5%–100%` Recall@10 at `4.53 ms`).

---

### Stack 22: Subquadratic Diffusion-AR, TTT, Long-Horizon Agentic & Scientific 1M-CP Stack
**Components:** `diffusion-llm-parallel-decode` (`Hybrid-DiffAR`) $\times$ `test-time-training-ttt-layers` (`DualChunk-TTT-Norm` + `SpectralGate-TTT`) $\times$ `online-conformal-agent-ood` (`Discounted-AdaCRC-KKT`) $\times$ `long-horizon-agent-memory-gc` (`EpochGC-TriTierMem` + `Adaptive-Decay-HazardGC`) $\times$ `alphafold-triangle-attn-opt` (`FlashTri-DP-Chunk` + `DAP-2D`) $\times$ `million-token-prefill-chunk-cp` (`Hier2D-PrefixZigZag-ChunkCP`) $\times$ `graph-transformer-sparse-kernels` (`HubSplit-BSR-GraphTC`)

- **Subquadratic Decoding & Fast Weights:** `Hybrid-DiffAR` (`KVBlock-ConfDiff` + MI-gated AR/EAGLE handoff) strictly Pareto-dominates both pure EAGLE-3 (`1.10×–1.57×`) and pure diffusion (`1.71×–2.33×`) with `100%` carry-chain accuracy, while `SpectralGate-TTT-MLP` (`b=64`, `6.47e-15` dual parity) cuts 256K state `36.0×` (`18.0×` decode speedup, `1.000` $\pm 12\sigma$ recall).
- **Long-Horizon Agents & Scientific 1M-CP:** `Discounted-AdaCRC-KKT` holds non-stationary OOD risk `0.047–0.054` (`3.42×–6.43×` cost cut) and `EpochGC-TriTierMem` ($E=16$) cuts 1,000-turn raw tokens `49.65×` (`15.82×` cost cut, `0.00%` stale facts); `FlashTri-DP-Chunk + DAP-2D` eliminates $O(N^3)$ Pairformer memory (`26.35 GB` vs `8,642.62 GB` at $N=5120$, `76.6×` speedup), `Hier2D-PrefixZigZag-ChunkCP` restores exact `1.0000×` 1M-token causal balance (`6.02×` over static Pass-KV), and `HubSplit-BSR-GraphTC` accelerates power-law/molecular graph transformers `10.86×–27.34×`.

---

## 2. Newly Formalized Collision Guardrails (C19–C28)

| ID | Colliding Labs / Regimes | Severity | Exact Quantitative Mechanism | Safe Architectural Mitigation |
| :--- | :--- | :--- | :--- | :--- |
| **C19** | `blackwell-tmem-megakernel` (`TMEM Column Overflow >512 Cols & Unpartitioned Epilogue`) | **HIGH** | Triple-buffered `768 > 512` TMEM cols/CTA fails SM100 allocation and forces 120-reg RF fallback spill (**`10.034×`** slower: `1,373.99` vs `136.93 µs`); `384 > 256` cols halves CTA occupancy (`2.389×` slower); unpartitioned XGrammar epilogue spikes demand to `272` regs (`3.876×` slower); static grid `<148` SMs idles `94.59%` of SMs (`10.224×` slower). | Enforce `TMEM-MegaFuse` (`<=256` TMEM cols/CTA for 2 CTAs/SM, `<=128` regs/thread via 4-role `setmaxnreg`, `AdaGrid` Split-KV/V) and `SpillFree-PartitionDP`. |
| **C20** | `soap-ddt24-codesign` × `async-rlvr-beyond-tau2` (`Uncoordinated SOAP+T24 Oscillation & Raw IS at tau>=4`) | **HIGH** | Uncoordinated SOAP + un-damped T24 leaks pruned-coordinate gradients through $Q_L/Q_R$, driving `15.515%` mean / `20.830%` late mask flips and **`23.35×`** worse loss (`0.3559` vs `0.0152`); rotated-basis 2:4 destroys `100%` of physical 2:4 blocks; raw unclipped IS at $\tau \ge 4$ explodes variance to `16.85`, collapsing ESS to `5.6%` and Pass@1 to **`4.0%`**. | Use `SparsityAware-AdaSOAP-T24` (subspace-projected masked Kronecker, `0.000%` late flips, Block-1024) + `VTrace-KLTrust-RLVR` (`89.5%–93.1%` ESS at $\tau \in [4, 8]$) + `CoEvolve-EAGLE3`. |
| **C21** | `cxl3-learned-kv-fabric` (`Unbudgeted CXL 3.1 Prefetch Saturation & 64B Random/Mutable BI Storms`) | **HIGH** | Unbudgeted aggressive CXL 3.1 prefetching saturates the link (`p99 rho = 0.975–0.992`), blowing up p99 fabric stall **`10.62×–65.68×`** (`0.0%` sub-ms attainment); 64B cacheline random reads collapse CXL BW `6.25×–10.16×` (`151×–180×` stall blowup); mutable in-place shared KV triggers `47.2–105.8 GB` MESI/BI-Inv storms. | Cap prefetch utilization with `HazardPrefetch-CXL` ($\rho_{\max} \le 0.72$, `100%` sub-ms attainment) and enforce zero-copy read-only `CoherentPool-KV` (`0.00 GB` BI traffic) with coalesced page reads. |
| **C22** | `memory-centric-pim-hbm4-sim` × `fp6-int3-weight-dequant-lut` (`HBM4-PIM Large-Batch B>=32 Compute Regression & Thermal Runaway`) | **HIGH** | Offloading prefill or large-batch $B \ge 32$ dense GEMMs to HBM4-PIM base die regresses **`13.91×`** on prefill and **`1.75×–3.25×`** (FP16) / **`3.98×–6.51×`** (INT4) on $B=32\text{--}64, L=1\text{K}$; ungated all-bank MACs hit `Tj = 97.2–110.3°C > 95°C` PROCHOT (`1.90×–2.11×` collapse); weight-only FP6 dequant loses `1.18×–2.40×` to Native FP8 TC past $B^*=104\text{--}109$. | Route strictly via `RooflineDispatch-HBM4-PIM` ($B \le B^*(L)$, $T_j \le 85^\circ\text{C}$) + `BankTileStream-PIM` (`0.0` FP64 parity) + `RooflineRD-Selector` ($B < B^*$ to SplitPlane FP6/INT3, $B \ge B^*$ to FP8 TC). |
| **C23** | `zero-overhead-privacy-teellm` × `zero-copy-rdma-gpudirect-async` (`Uncoalesced 4KB TEE Bounce & IBGDA Doorbell/QP Storm`) | **HIGH** | Uncoalesced 4 KB encrypted PCIe bounce copies inflate decode latency **`20.09×`** (B200) to **`25.09×`** (H100 CC); per-thread IBGDA doorbell storms (`1,792` serialized MMIOs) blow up p99 **`16.46×`** (`247.66` vs `15.05 µs`); unbounded `>4,096` QPs spill CX-7/8 SRAM (`2.42×` p99); uncoalesced CQs (`M_cq=1`) add `2.45×` p99. | Enforce `CoalescedPipe-TEE` (`+1.63%` B200 NVLink-5 TEE-I/O) + `Q-EncKV` (`3.63×` encrypted KV cut) + `CoalescedIBGDA-QP` (warp-leader WQE batching, `0` QP SRAM spills, `16×` CQE cut) + `AdaptRoute-RDMA`. |
| **C24** | `nvme-zns-cxl-checkpoint-tiering` × `spot-preemptible-training-mdp` (`ZNS Mixed-Lifetime GC WAF>2.5 & Spot 30s Notice Overrun`) | **HIGH** | Mixing short-lived KV pages and long-lived checkpoints in shared ZNS zones causes **`WAF = 2.881–2.983 > 2.5`**, `52.3×–63.1×` concurrent read p99 blowup (`8.22–8.27 ms`), and `2.9×` endurance loss; `>14` open zones trigger `3,640` rejections (`12.6×` stall); sync PFS on 30s spot notice takes `38.7–319.7 s` (`47.4` SIGKILLs/run). | Enforce `ZoneSeg-CXL-ZNS + CXL-CoalesceRing` (`WAF = 1.000`, `<=14` open zones, `0.00 s` GPU stall) + `CorrelatedSpot-MDP-Elastic` + `MultiAZ-CorrSpread` ($M^*=2$, `14.20 s < 30 s` drain). |
| **C25** | `cooling-liquid-thermal-throttling` × `photonic-optical-interconnect-sim` × `energy-carbon-aware-fleet-sched` (`NVL72 120kW PROCHOT Cascade & Stop-the-World OCS`) | **HIGH** | Uncapped NVL72 reactive PROCHOT triggers `231` events turning 1 throttled GPU into a **`2.50×`** 72-GPU barrier straggler while surging to **`133.97 kW`** (`1,216` breaker trips, `23.22 kW/ms` ramp); air cooling undergoes thermal runaway at `74.68 kW`; stop-the-world MEMS-OCS drops MFU `-27.5 pp` and unbuffered fast-OCS drops `16.8%` packets. | Deploy `ThermoMPC-NVL72 + PhaseStagger-SlewGuard` (`0` PROCHOT, `<=119.75 kW`, `6.15×` ramp cut) + `ShadowOCS-TopoOpt` (make-before-break) + `SyncSlot-CPO` + `FaultGuard-OCS` + `CarbonShift-HystOpt`. |
| **C26** | `diffusion-llm-parallel-decode` × `test-time-training-ttt-layers` × `world-model-video-rollout-sim` × `audio-duplex-interrupt-bargein` (`Full-Bidirectional Diffusion KV Blowup & Unclipped TTT/No-AEC Collapse`) | **HIGH** | Full-bidirectional diffusion without prefix KV recomputes $O(SL^2)$ every step (**`154×–1,653×`** slower at 32K, `13,971 ms/tok`); unguarded parallel unmasking drops carry-chain accuracy to `17.5%` and syntax to `2.5%`; unclipped TTT $\eta$ explodes on $\pm 12\sigma$ (`0.000` recall); pure window world KV hits `0.00%` loop closure; un-AEC audio hits `84%` self-echo. | Use `Hybrid-DiffAR` (`KVBlock-ConfDiff` + MI guard) + `SpectralGate-TTT` ($b \in [16, 64]$) + `AnchorLoop-WorldKV` + `DualStream-BargeGuard + ZeroCopy-KVRingSpec`. |
| **C27** | `preference-opt-dpo-ipo-grpo-math` × `verifier-free-selfplay-rlvr` × `continual-lora-merging-catastrophe` × `online-conformal-agent-ood` (`Uncalibrated DPO/Self-Play Collapse & Continual LoRA Forgetting`) | **HIGH** | Unregularized DPO under $\eta=0.25\text{--}0.30$ noise drops win-rate `-27 pp`, collapses `98.5%` of chosen log-probs, and blows up length `3.32×`; uncalibrated self-play collapses Hard OOD to `0.0%–0.1%` (`96.3%` reward-hack without DualAudit); naive $1/K$ LoRA avg collapses to `13.81%` at $K=64$; offline Split-CRC violates OOD risk `2.27×`. | Deploy `LenNorm-RobustIPO-Anchor` / `Anchor-DrGRPO` + `ZoneOpt-SelfPlay-RLVR` (`DualAudit m=6`) + `OrthoMoE-LoRA` (`100%` at $K=64$) + `Discounted-AdaCRC-KKT` + `EpochGC-TriTierMem` ($E=16$). |
| **C28** | `alphafold-triangle-attn-opt` × `million-token-prefill-chunk-cp` × `graph-transformer-sparse-kernels` × `silent-data-corruption-sdc-guard` × `noniid-wan-diloco-byzantine` (`O(N^3) Pairformer / 1M-CP Imbalance OOM & Unprotected WAN Byzantine / SDC`) | **HIGH** | Materialized $O(N^3)$ Pairformer OOMs H100 at $N=1024$ (`82.35 GB`) and hits `8,642.62 GB` at $N=5120$; static global zig-zag 1M-CP hits `2.767×` imbalance (`60%` idle, `26%` MFU) and pure Ulysses $CP>8$ OOMs (`171.8 GB`); DMR wastes `100%` FLOPs while all-ones ABFT misses `100%` of dual flips; naive WAN mean diverges to `25,891 nats` under $f=1/8$ Byzantine worker. | Use `FlashTri-DP-Chunk + DAP-2D` ($O(N^2)$) + `Hier2D-PrefixZigZag-ChunkCP` (`1.000×` balance, `1×` KV) + `HubSplit-BSR-GraphTC` + `RandProj-FP32-ABFT` (`0.1465%`) + `ByzGuard-SCAFFOLD-DiLoCo` / `GeoMed-Hadamard-DiLoCo`. |
