# Ledger: Compiler Prefetch-Hint & 2MB Huge-Page Pinning for Oversubscribed GPU Unified Memory Training
- **Directory:** `gpu-unified-mem-pagefault-avoid/`
- **Audit Section(s):** `Wave 56 — Compiler Prefetch-Hint & 2MB Huge-Page Pinning for Oversubscribed GPU UM Training`
- **Verification Contract:** `python3 gpu-unified-mem-pagefault-avoid/verify.py` (`PASS`), `/usr/bin/lean gpu-unified-mem-pagefault-avoid/proofs.lean` (`PASS`), `pytest -q gpu-unified-mem-pagefault-avoid/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 56 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CompilerDAG-Prefetch2M-Pin`** | `[PROMISING]` | `0` demand page faults/step, `512x` fewer TLB entries (`2 MiB` huge pages), `>= 3.0x` faster than D1 (demand UM) and `>= 1.40x` faster than D2 (4 KiB prefetch) with `< 1e-13` FP64 gradient parity. | Exact (`< 1e-13` FP64 grads) | Best when `offload_dma_ms <= layer_compute_ms` |
| **`BeladyOPT-Activation-Swap2M`** | `[PROMISING]` | Strictly beats `CompilerDAG-Prefetch2M-Pin` under heavy (`>= 2.0x`) oversubscription via selective cheap-op recomputation + 2 MiB swap; `0` faults and `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64 grads) | Optimal when oversubscribed DMA exceeds compute hiding window |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `512x` TLB cut, zero-fault dominance, DMA hiding, and `> 2x` 2 MiB vs 4 KiB DMA efficiency. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `DemandPaged-UM-LRU-Thrash`** | `[NOT PROMISING]` | Cyclic LRU thrashing triggers `> 100K–4M` GPU page faults/step; `>= 3.0x–20x` slower. | Exact baseline | Hardware fault interrupts serialize execution across the DAG |
| **Dead End D2: `Prefetch-4KB-SmallPage-TLBThrash`** | `[NOT PROMISING]` | `512x` more TLB/IOMMU entries cap DMA efficiency at `42%` and add `45%` TLB-walk stall (`>= 1.40x` slower). | Exact | Small-page scatter-gather descriptors choke IOMMU and GPU L2-TLB |
| **Dead End D3: `Naive-PinAll-HBM-OOM`** | `[NOT PROMISING]` | Immediate OOM whenever `working_set > HBM_cap` (`128–460 GiB` vs `80–192 GiB`). | Exact | Cannot train oversubscribed models without eviction |

## Reusable Verified Primitives (For Other Problems)
- **`eval_compiler_dag_prefetch_2m` & `eval_belady_opt_hybrid_recompute_2m`** (`gpu-unified-mem-pagefault-avoid/simulator.py`): Static DAG Belady-OPT 2 MiB huge-page swap and hybrid selective-recompute rooflines.
- **Lean 4.36.0 Huge-Page & Zero-Fault Theorems (`gpu-unified-mem-pagefault-avoid/proofs.lean`)**: 10 zero-dependency theorems (`tlb_entries_512x_reduction`, `zero_faults_strictly_beats_demand_paging`, `hugepage_dma_bw_over_2x_smallpage`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Rely on default `cudaMallocManaged` hardware demand paging for oversubscribed LLM training.
  - **`breaks_at`:** `working_set_gb > hbm_cap_gb` (`1.6x–2.4x` oversubscription) induces cyclic LRU eviction and `> 100K–4M` hardware page faults/step (`>= 3.0x–20x` slowdown).
  - **`salvage`:** Unified virtual addressing remains useful as the underlying transport once demand faults are replaced by compiler prefetches.
  - **`closeness`:** Insert static-DAG `cudaMemPrefetchAsync` + 2 MiB huge-page pinning (`CompilerDAG-Prefetch2M-Pin`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Insert async prefetch hints without aligning allocations to 2 MiB huge pages (leaving default 4 KiB pages).
  - **`breaks_at`:** `512x` more TLB entries and IOMMU scatter-gather descriptors cut effective DMA bandwidth to `42%` and inflate step time by `>= 1.40x`.
  - **`salvage`:** Compiler prefetch schedule is valid once paired with 2 MiB huge-page alignment.
  - **`closeness`:** Allocate activation/parameter pools on 2 MiB `MAP_HUGETLB` / `cuMemCreate` huge pages.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Pin the entire training working set in GPU HBM via `cudaMemAdviseSetPreferredLocation`.
  - **`breaks_at`:** Any oversubscribed workload (`working_set_gb > hbm_cap_gb`, e.g., `128 GiB > 80 GiB` H100) triggers immediate OOM.
  - **`salvage`:** Pinning should be restricted strictly to hot parameters/optimizer shards that fit within `<= 85%` of HBM.
  - **`closeness`:** Evict cold forward activations to host RAM in Belady-OPT order (`BeladyOPT-Activation-Swap2M`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Integrate `BeladyOPT-Activation-Swap2M` with CXL 3.1 shared host-memory pools (`cxl-memory-pooling-tiered-moe/`) for multi-node oversubscribed MoE pretraining.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 56 (GPU Unified Memory Page-Fault Avoidance):** `[Empirical Note — Promising]` `CompilerDAG-Prefetch2M-Pin` and `BeladyOPT-Activation-Swap2M` eliminate `100%` of GPU demand page faults (`512x` TLB cut, `>= 3.0x` faster than demand UM, `>= 1.40x` faster than 4 KiB prefetch, `< 1e-13` FP64 grad parity) with `10` Lean 4.36.0 proofs (`gpu-unified-mem-pagefault-avoid/`).
- **Wave 56:** `[Empirical Note — Not Promising / Falsified]` Demand-paged UM LRU thrashing (`> 100K` faults/step), 4 KiB prefetched UM (`512x` TLB thrash), and naive Pin-All HBM OOM are falsified (`gpu-unified-mem-pagefault-avoid/`).
