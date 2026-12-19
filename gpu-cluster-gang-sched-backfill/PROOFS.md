# Proofs: Topology-Aware Gang Scheduling with Conservative Easy-Backfilling

## 1. Non-Starvation & Shadow-Reservation Invariant

Let the cluster consist of $M = 16$ NVLink pods of $P = 256$ GPUs ($4096$ GPUs total). When the head-of-line (HoL) gang job $J_0$ cannot start immediately, the scheduler computes its earliest topology-aligned start time $t_{\text{res}}$ and reserved pod set $R \subseteq \{0,\dots,15\}$ with $|R| = \lceil g_0 / P \rceil$.

A queued job $J_k$ ($k > 0$) is admitted by `TopoAware-Conservative-EasyBackfill` only if:
- **Rule A (Time-Safe Backfill):** $t_{\text{now}} + d_k \le t_{\text{res}}$, so $\max(t_{\text{res}}, t_{\text{now}} + d_k) = t_{\text{res}}$, guaranteeing all GPUs used by $J_k$ are freed before $J_0$'s shadow reservation starts; OR
- **Rule B (Disjoint-Pod Backfill):** $J_k$ allocates exclusively from pods $p \notin R$, leaving every GPU in $R$ untouched.

Therefore, neither Rule A nor Rule B can ever delay $t_{\text{res}}$, guaranteeing bounded HoL wait and zero starvation for 1024–4096 GPU training jobs.

## 2. Zero Spine Fragmentation & Best-Fit Pod Packing

Every gang job of size $g$ requires at least $p_{\min}(g) = \lceil g / P \rceil$ pods. `SlackAware-PodPack-Backfill` enforces $p_{\text{used}} = p_{\min}(g)$ (zero extra spine hops, fragmentation slowdown $= 1.000\times$) and packs $\le 256$-GPU jobs into the tightest already-partially-occupied pod, preserving full $256$-GPU pods for 512–4096 GPU gang jobs.

## 3. Machine-Checked Lean 4 Theorems (`proofs.lean`)

Verified via `/usr/bin/lean gpu-cluster-gang-sched-backfill/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms):
1. `cluster_16x256_is_4096`
2. `conservative_backfill_time_safe`
3. `disjoint_pod_backfill_preserves_hol`
4. `topo_aligned_zero_extra_hops`
5. `fragmentation_increases_hops`
6. `frag_slowdown_inflates_gpu_hours`
7. `gang_alloc_respects_capacity`
8. `gang_release_conserves_gpus`
9. `backfill_strictly_raises_utilization`
10. `exact_pod_counts_256_and_4096`
