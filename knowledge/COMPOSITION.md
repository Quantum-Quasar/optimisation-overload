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
