# Graveyard — Rejected & Failed Data-Parallel Memory/Training Designs

Each entry below documents a concrete failure mode quantified against **DeepSpeed ZeRO-3 Partitioned Gather-Compute-Release + Reduce-Scatter** (`microsoft/DeepSpeed` ZeRO Stage 3).

---

## 1. `[NOT PROMISING]` Replicated Data Parallelism (DDP — Stage 0) on Large Models

- **Design:** Replicate all FP16 parameters (`2Ψ`), FP16 gradients (`2Ψ`), and FP32 AdamW states (`12Ψ`) across all `N_d` data-parallel GPUs (`16Ψ` bytes/GPU), synchronizing via global Ring `AllReduce`.
- **Why it fails:** Cluster-wide memory redundancy grows linearly as `(N_d - 1) · 16Ψ` (proved in `proofs.lean`: `zero3_cluster_redundancy_eliminated`). Scaling from 8 to 64 GPUs yields **zero** extra model-capacity headroom per GPU.
- **Quantitative `breaks_at` threshold:** Breaks whenever `16 · Ψ > HBM_GPU`:
  - A **7B-parameter** model requires **`112 GB`** of model state alone per GPU — instant OOM on an 80 GB H100 under DDP, regardless of whether you have 8 or 1,024 GPUs!
  - Under **ZeRO-3** on `N_d = 8` GPUs, persistent state drops **`8.00×`** to **`14 GB/GPU`** (and on `N_d = 64` GPUs, **`1.75 GB/GPU`**), fitting effortlessly with only **`1.50×`** DDP communication volume.

---

## 2. `[NOT PROMISING]` Un-Prefetched (Blocking) ZeRO-3 Layerwise `AllGather`

- **Design:** Execute ZeRO-3's layerwise `AllGather(l)` synchronously right before computing layer `l` in both forward and backward passes, stalling GPU Tensor Cores until every ring transfer finishes.
- **Why it fails:** Because ZeRO-3 increases communication volume from `2Ψ` to `3Ψ` (`1.5×` DDP), serializing every layer's `AllGather` and `ReduceScatter` directly onto the critical path adds `100%` of communication latency to compute time (`t_comp + t_comm`) instead of hiding it behind the previous layer's GEMM (`max(t_comp, t_comm)`).
- **Quantitative `breaks_at` threshold:** Breaks whenever `t_comm > 0` (proved in `proofs.lean`: `prefetch_overlap_latency_bound`). In our 6-layer MLP benchmark (`sim.py`), blocking ZeRO-3 takes **`0.0673 ms/step`** at `N_d = 8` vs **`0.0385 ms/step`** with 1-layer async prefetching (**`1.75×`** slowdown from un-overlapped stalls!), while 1-layer prefetching adds only `2 · L_max` transient bytes.

---

## 3. `[NOT PROMISING]` Pure FP16 Parameter Shards Without Sharded FP32 Master Weights

- **Design:** Try to shrink ZeRO-3 memory even further from `16Ψ / N_d` to `12Ψ / N_d` by dropping the sharded FP32 master parameter copy (`4Ψ / N_d`) and applying AdamW updates directly to the FP16 parameter shards.
- **Why it fails:** IEEE-754 FP16 has only 10 mantissa bits (`eps_fp16 = 2^-10 ≈ 9.77e-4`). Whenever `|lr · update| < 0.5 · eps_fp16 · |w|`, the weight update rounds to **exact zero** in FP16 — silently freezing training!
- **Quantitative `breaks_at` threshold:** Breaks whenever `lr · |grad| < 4.9e-4 · |w|`. In our ablation (`fp16_no_master_underflow_ablation`, `100` steps at `lr = 1e-4`, `grad = 0.5`, `w_0 = 1.0`), pure FP16 registers **`0.000000`** total parameter movement (100% stalled!), whereas ZeRO-3's sharded FP32 master copy moves **`0.005001`** (matching exact `0.005000`) at only `4Ψ / N_d` bytes/rank.
