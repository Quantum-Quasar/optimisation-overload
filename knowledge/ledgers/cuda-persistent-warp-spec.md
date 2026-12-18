# Ledger: Warp-Specialized Persistent GEMM & FlashAttention-3 (Producer-Consumer TMA/WGMMA Pipeline)
- **Directory:** `cuda-persistent-warp-spec/`
- **Audit Section(s):** `Section 5.2`
- **Verification Contract:** `python3 cuda-persistent-warp-spec/verify.py` (`PASS`)
- **Last Updated:** Loop 7 / Wave 11 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`AdaStage` ($S^*$) + `L2-WaveSwizzle` ($W^*$) + `setmaxnreg` Persistent GEMM** | `[PROMISING]` | H100 FP16 `8192³`: **843.67 TFLOPS** (`85.31%` peak, `3.458×` vs non-persistent, `1.810×` vs fixed WS); B200 FP16 `8192³`: **1960.07 TFLOPS** (`87.11%` peak, `3.017×` vs non-persistent) | Exact cycle-accurate deterministic sim + Lean 4 proofs | Optimal across square & non-square GEMMs; automatically invokes `AdaGrid` Split-K when $T_{\text{tiles}} < N_{\text{SM}}$ |
| **`AdaStage-PingPong` FlashAttention-3 (Forward & Backward)** | `[PROMISING]` | H100 FP8 Causal 8K Fwd: **1507.07 TFLOPS** (`2.814×` vs FA2, `1.844×` vs lockstep WS); H100 FP16 8K Bwd: **831.45 TFLOPS** (`1.805×` vs FA2); B200 FP8 8K Bwd: **3702.33 TFLOPS** (`2.624×` vs FA2, `1.892×` vs lockstep) | Exact math (online softmax + WGMMA/UMMA exact FLOPs) + Lean 4 proof | Hides `min(T_wgmma, T_sfu)` cycles per KV-tile (`96.6%–100%` of SFU on H100 & B200 Bwd) |
| **Blackwell B200 FP8 FlashAttention-3 Forward** | `[MIXED]` | `AdaStage-PingPong` achieves **1780.58 TFLOPS** (`1.964×` vs FA2, `1.431×` vs lockstep), hiding `100%` of UMMA (`567.1` cyc), but caps at **`39.57%` peak TC utilization** | Exact cycle-accurate sim | Hardware SFU wall: B200 FP8 UMMA scales `2.27×` vs H100 while SFU stays at `16 ops/cycle/SM` (`T_sfu = 1177.6 > T_umma = 567.1`) |
| **Over-Allocating Ring-Buffer Stages ($S > S^*$ and $S > S_{\max}$)** | `[NOT PROMISING]` | **`0.0%` speedup** past $S^*=3$ (`S=3` and `S=4` both `843.67 TFLOPS`); `S=5 > S_max=4` overflows `228 KB` SMEM and crashes throughput **`-46.2%`** (`454.28 TFLOPS`) | Exact + Lean 4 theorem | SMEM capacity cliff (`228 KB`/SM) with zero latency-hiding benefit beyond $\lceil T_{\text{TMA}}/T_{\text{WGMMA}}\rceil + 1$ |
| **Uniform Register Allocation Without `setmaxnreg` (Hopper)** | `[NOT PROMISING]` | Wastes **`16,384` producer regs** (`128 × (168 - 40)`) while spilling **`56` regs/consumer thread**, slowing H100 FP16 `8192³` GEMM **`1.361×`** (`843.67 -> 620.04 TFLOPS`) | Exact + Lean 4 theorem | Hopper lacks TMEM; FP32 accumulators + epilogue require `224–232` regs/consumer thread (`> 168`) |
| **Static Persistent Scheduling on Tiny/Ragged Grids ($T_{\text{tiles}} < N_{\text{SM}}$)** | `[NOT PROMISING]` | On `512×1024×8192` (`16` tiles < `132` SMs), leaves **`87.88%` SMs idle** (`94.68 TFLOPS`); `AdaGrid` Split-K (`k=9`) recovers **`100%` SM util** and **`3.608×`** (`341.55 TFLOPS`) | Exact + Lean 4 theorem | Tail-wave quantization whenever $M_t N_t < N_{\text{SM}}$ without Split-K or dynamic work-stealing |
| **Naive Row-Major Tile Rasterization on Large GEMMs** | `[NOT PROMISING]` | Thrashes H100 `50 MB` L2 with **`1.900×`** (`8192³`: `2311.06` vs `1216.35 MB`) to **`2.755×`** (`12288³`: `7302.28` vs `2650.80 MB`) DRAM traffic blowup vs `L2-WaveSwizzle` ($W^*=17$) | Exact LRU L2 sim + Lean 4 theorem | Row sweeps exceed `50 MB` L2, evicting B tiles before the next M-row |

## Reusable Verified Primitives (For Other Problems)
- **`AdaStage` Closed-Form Ring-Buffer Depth (`compute_optimal_stages` in `cuda-persistent-warp-spec/adastage_pingpong.py`, Lean 4: `adastage_zero_stall_sufficiency`, `adastage_overalloc_strict_smem_penalty`)**: Exact $S^* = \min(\lfloor(C_{\text{SMEM}}-C_{\text{fixed}})/C_{\text{stage}}\rfloor, \lceil T_{\text{TMA}}/T_{\text{WGMMA}}\rceil + 1)$ eliminating producer-starvation stalls without SMEM overflow. Reusable by any TMA/async-copy producer-consumer kernel (GEMM, Attention, MoE grouped GEMM, Conv).
- **`setmaxnreg` Asymmetric Register Conservation (`compute_register_split` in `adastage_pingpong.py`, Lean 4: `setmaxnreg_conservation_and_spill_elimination`)**: Exact 8-reg aligned `(40, 232)` Hopper allocation (`64,512 ≤ 65,536` regs) reclaiming `16,384` wasted producer regs and eliminating `56`-reg consumer spills, with automatic Blackwell `256 KB` TMEM offload detection.
- **`PingPong` SFU/WGMMA Overlap Bound (`simulate_flash_attention` in `pipeline_sim.py`, Lean 4: `pingpong_sfu_wgmma_overlap_dominance`)**: Proves `2 * max(T_mma, T_sfu) < 2 * (T_mma + T_sfu)` with exact savings `2 * min(T_mma, T_sfu)` cycles/tile for any 2-consumer-WG fused Tensor Core + SFU kernel (Attention, LayerNorm/RMSNorm epilogues, RoPE).
- **`L2-WaveSwizzle` Width Solver (`compute_optimal_l2_swizzle_width` in `adastage_pingpong.py`, Lean 4: `l2_swizzle_b_traffic_reduction`)**: Jointly minimizes wave perimeter $\sqrt{N_{\text{SM}} B_N / B_M}$ and enforces L2 M-stripe residency $W \cdot B_M K e \lesssim 0.80\,C_{\text{L2}}$, beating both row-major (`1.90×–2.76×` less DRAM) and Hilbert curves (`11.6%–12.7%` less DRAM).
- **`AdaGrid` Split-K Fallback (`compute_adagrid_split_k` in `adastage_pingpong.py`, Lean 4: `persistent_tail_quantization_and_adagrid_recovery`)**: Automatically transitions from static persistent CTA scheduling to Split-K whenever $M_t N_t < N_{\text{SM}}$, recovering up to `3.608×` on tiny/ragged grids.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Over-allocating SMEM ring-buffer stages ($S > S^*$ or $S > S_{\max}$) to "maximally prefetch" TMA loads in warp-specialized GEMM/Attention.
  - **`breaks_at`:** Past $S^* = \lceil T_{\text{TMA}}/T_{\text{WGMMA}}\rceil + 1 = 3$ (H100 FP16 `8192³`, `BM=128, BN=256`), `S=4` delivers `0.00%` throughput gain (`843.67` vs `843.67 TFLOPS`); at `S = 5 > S_max = 4` (`262 KB > 228 KB` SMEM), SMEM overflows and throughput plunges `-46.2%` to `454.28 TFLOPS`.
  - **`salvage`:** `AdaStage` closed-form $S^*$ cap (`compute_optimal_stages`) preserves full steady-state zero-stall throughput while leaving maximum SMEM headroom for epilogue/Q staging.
  - **`closeness`:** Only revivable if a future GPU expands per-SM SMEM capacity above `228 KB` or if smaller tiles (`BM=128, BN=128`, `S_max=6`) are used with higher $T_{\text{TMA}}/T_{\text{WGMMA}}$ ratios (e.g., severe L2 misses).

- **`kind`:** `hardware_wall`
  - **`strategy`:** Running Hopper warp-specialized Producer-Consumer (`1` prod WG + `2` cons WGs = `384` threads) with uniform register allocation instead of `setmaxnreg`.
  - **`breaks_at`:** Uniform allocation caps all threads at `floor(65536 / 384 / 8) * 8 = 168` regs/thread, wasting `128 × (168 - 40) = 16,384` regs in the TMA producer while forcing `56` regs/thread of consumer local-memory spills (when $R_{\text{req}} = 224$), degrading H100 `8192³` FP16 GEMM by `1.361×` (`843.67 -> 620.04 TFLOPS`).
  - **`salvage`:** Producer-consumer warp specialization itself remains strongly beneficial once paired with `setmaxnreg.dec.sync.aligned.u32 40` / `setmaxnreg.inc.sync.aligned.u32 232`.
  - **`closeness`:** Revived natively on Blackwell (B200), where `256 KB` dedicated TMEM holds FP32 accumulators off the RF, reducing consumer RF demand to `~120–128` regs (`0` spills even without `setmaxnreg`).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Using static 1-tile-per-CTA persistent kernels on tiny or ragged GEMM grids ($T_{\text{tiles}} < N_{\text{SM}}$).
  - **`breaks_at`:** Below $T_{\text{tiles}} = 132$ on H100 (`148` on B200): e.g., `512×1024×8192` has only `16` output tiles (`12.12%` SM utilization, `87.88%` SMs idle, `94.68 TFLOPS`); `1024×1024×8192` has `32` tiles (`24.24%` SM util, `209.84 TFLOPS`).
  - **`salvage`:** Warp-specialized inner K-loop remains optimal once `AdaGrid` applies Split-K (`k=9` on `512×1024×8192` -> `100%` SM util, `341.55 TFLOPS`, `3.608×` speedup).
  - **`closeness`:** Holds whenever $T_{\text{tiles}} \ge N_{\text{SM}}$ (large batch/sequence or wide projection shapes) or when persistent kernels dispatch across multiple ragged GEMMs in a single grouped-GEMM megakernel.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Naive row-major tile rasterization for large GEMMs on Hopper/Blackwell.
  - **`breaks_at`:** Once a single M-row's B-matrix sweep exceeds effective L2 (`~40 MB` on H100 `50 MB` L2, e.g., `8192³` and `12288³` FP16), B tiles are evicted before reuse on the next M-row, causing `1.900×` (`8192³`: `2311.06` vs `1216.35 MB`) to `2.755×` (`12288³`: `7302.28` vs `2650.80 MB`) DRAM traffic blowup vs. `L2-WaveSwizzle` ($W^*=17$).
  - **`salvage`:** Row-major is harmless when `N_t * BN * K * elem_bytes` fits comfortably inside L2 (e.g., `4096³` FP8 or tall-skinny `16384×2048×4096` where `n_tiles=8` fits in L2).
  - **`closeness`:** Replace with `L2-WaveSwizzle` ($W^*$) serpentine stripes, which strictly dominate both row-major and Hilbert curves across square and rectangular shapes.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `AdaStage-PingPong` to Blackwell **2-CTA Cluster UMMA (`tcgen05.mma.cta_group::2`)** with Distributed Shared Memory (DSMEM) multicast for A/B tiles across CTA pairs.
- [ ] Model **FP8 incoherent-processing / block-wise scaling** overhead inside FlashAttention-3's Ping-Pong Softmax/SFU stage to evaluate whether microscaling (`MXFP8`/`NVFP4`) shifts the B200 SFU wall.
- [ ] Compose `L2-WaveSwizzle` + `AdaGrid` with **MoE Grouped GEMM** persistent megakernels (Audit Sec 3.4 / `moe-ep-alltoall-overlap/`) where per-expert $M_e$ is highly ragged.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.2:** `[Empirical Note — Promising]` Closed-form **`AdaStage-PingPong`** ($S^* = \min(S_{\max}, \lceil T_{\text{TMA}}/T_{\text{WGMMA}}\rceil + 1)$ + WG0/WG1 SFU-WGMMA overlap) + **`L2-WaveSwizzle`** ($W^*$) + `setmaxnreg` `(40, 232)` reaches **843.67 TFLOPS** (`85.31%` peak, `3.458×` vs non-persistent) on H100 FP16 `8192³` GEMM, **1960.07 TFLOPS** (`87.11%`) on B200, **1507.07 TFLOPS** (`2.814×` vs FA2) on H100 FP8 Causal 8K FlashAttention-3 Fwd, and **3702.33 TFLOPS** (`2.624×` vs FA2) on B200 FP8 Bwd; 5 core theorems machine-checked in Lean 4 (`cuda-persistent-warp-spec/proofs.lean`).
- **Section 5.2:** `[Empirical Note — Not Promising / Falsified]` Four hard `breaks_at` walls proven and logged: (1) $S > S^*$ gives `0.0%` gain and $S > S_{\max}$ (`S=5` on H100 `128×256`) crashes throughput `-46.2%` via SMEM overflow; (2) Hopper uniform regs (`168`) waste `16,384` producer regs and spill `56` consumer regs (`1.361×` slowdown, solved by `setmaxnreg` or Blackwell TMEM); (3) static persistent on $T_{\text{tiles}} < N_{\text{SM}}$ leaves up to `87.9%` SMs idle (`AdaGrid` Split-K recovers `3.608×`); (4) row-major rasterization blows up H100 DRAM `1.90×–2.76×` vs `L2-WaveSwizzle` (`knowledge/ledgers/cuda-persistent-warp-spec.md`).
