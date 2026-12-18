# `cuda-persistent-warp-spec` — Warp-Specialized Persistent GEMM & FlashAttention-3 (Audit Sec 5.2)

Deterministic, cycle-accurate SM/CTA pipeline simulator, novel scheduling algorithms (**`AdaStage-PingPong`**, **`L2-WaveSwizzle`**, **`AdaGrid`**), adversarial falsification (`breaks_at`) suite, and machine-checked **Lean 4.36.0** core proofs for Hopper (**H100-SXM5**) and Blackwell (**B200-SXM**) warp-specialized persistent kernels.

## Architecture & Files

| File | Purpose |
| :--- | :--- |
| `hw_specs.py` | Exact H100-SXM5 (`132` SMs, `228 KB` SMEM, `65,536` regs, `50 MB` L2, `setmaxnreg`) & B200-SXM (`148` SMs, `228 KB` SMEM + `256 KB` TMEM, `126 MB` L2, UMMA) specs. |
| `adastage_pingpong.py` | Novel closed-form **`AdaStage`** ($S^*$), **`setmaxnreg`** 8-reg split, **`L2-WaveSwizzle`** ($W^*$) + LRU L2 simulator, and **`AdaGrid`** Split-K fallback. |
| `pipeline_sim.py` | Cycle-accurate discrete-event SM/CTA pipeline simulator for Persistent GEMM (5 regimes) & FlashAttention-3 Forward/Backward (3 regimes). |
| `benchmarks.py` | Deterministic GEMM, FlashAttention-3, and 4-way adversarial falsification benchmark suite. |
| `proofs.lean` | 5 machine-checked theorems in pure Lean 4.36.0 core (`0 sorry`, `0 custom axioms`). |
| `PROOFS.md` | Mathematical derivations mapped 1-to-1 to `proofs.lean`. |
| `tests/test_simulator.py` | `pytest` unit, parity, determinism, and falsification boundary tests. |
| `verify.py` | Deterministic verification entrypoint (`<10s`, exits `0`, runs `lean` + `pytest` + claim checks). |
| `claim.json` | Canonical v1 machine-readable verification contract. |

## Headline Quantitative Results

### 1. Persistent GEMM Ablation (`8192 × 8192 × 8192`, FP16)

| Method | H100 TFLOPS (% Peak) | H100 DRAM TAF | B200 TFLOPS (% Peak) | B200 DRAM TAF |
| :--- | :---: | :---: | :---: | :---: |
| `non_persistent` (row-major, uniform regs) | 244.01 (24.67%) | 8.609× | 649.59 (28.87%) | 7.594× |
| `persistent_linear` (row-major, uniform regs) | 244.65 (24.74%) | 8.609× | 653.32 (29.04%) | 7.594× |
| `persistent_hilbert` (Hilbert L2, uniform regs) | 460.42 (46.55%) | 5.125× | 1552.85 (69.02%) | 1.641× |
| `warp_spec_fixed` (`S=2, W=4`, `setmaxnreg`) | 466.04 (47.12%) | 7.094× | 1147.11 (50.98%) | 6.313× |
| **`adastage_l2swizzle` (`S*=3, W*=17/22`)** | **843.67 (85.31%)** | **4.531×** | **1960.07 (87.11%)** | **1.943×** |

### 2. FlashAttention-3 Causal (`B=4, H=32, N=8192, D=128`)

| Config | `fa2_non_persistent` | `fa3_ws_lockstep` | **`fa3_adastage_pingpong`** | Speedup (vs FA2 / Lockstep) |
| :--- | :---: | :---: | :---: | :---: |
| H100 FP16 Fwd | 361.13 TFLOPS | 522.60 TFLOPS | **621.21 TFLOPS** (`100%` SFU hidden) | **1.720× / 1.189×** |
| H100 FP8 Fwd | 535.51 TFLOPS | 817.30 TFLOPS | **1507.07 TFLOPS** (`76.2%` peak) | **2.814× / 1.844×** |
| H100 FP16 Bwd | 460.66 TFLOPS | 677.53 TFLOPS | **831.45 TFLOPS** (`84.1%` peak) | **1.805× / 1.227×** |
| B200 FP8 Fwd | 906.50 TFLOPS | 1244.63 TFLOPS | **1780.58 TFLOPS** (SFU wall @ `39.6%`) | **1.964× / 1.431×** |
| B200 FP8 Bwd | 1410.81 TFLOPS | 1956.68 TFLOPS | **3702.33 TFLOPS** (`82.3%` peak) | **2.624× / 1.892×** |

### 3. Adversarial Falsifications (`breaks_at`)
1. **Ring-Buffer Over-Allocation ($S > S^*$, $S > S_{\max}$):** `0.0%` gain from $S=3 \to 4$ (`843.67 TFLOPS` identical); $S=5 > S_{\max}=4$ overflows `228 KB` SMEM and drops throughput `-46.2%` (`454.28 TFLOPS`).
2. **Uniform Registers Without `setmaxnreg` (Hopper):** Wastes `16,384` producer regs (`128 × (168 - 40)`), spills `56` regs/consumer thread, slowing H100 GEMM by `1.361×` (`843.67 -> 620.04 TFLOPS`).
3. **Static Persistent on Tiny Grids ($T_{\text{tiles}} < N_{\text{SM}}$):** On `512×1024×8192` (`16` tiles < `132` SMs), static persistent stalls at `12.12%` SM utilization (`94.68 TFLOPS`); `AdaGrid` Split-K (`k=9`) recovers `100%` SM utilization (`341.55 TFLOPS`, `3.608×`).
4. **Naive Row-Major L2 Thrashing:** Blows up H100 DRAM traffic `1.900×` on `8192³` and `2.755×` on `12288³` vs. `L2-WaveSwizzle` ($W^* = 17$, which also beats Hilbert by `11.6%–12.7%`).

## Reproduction Commands

```bash
python3 cuda-persistent-warp-spec/verify.py
pytest cuda-persistent-warp-spec/
lean cuda-persistent-warp-spec/proofs.lean
python3 cuda-persistent-warp-spec/benchmarks.py
```
