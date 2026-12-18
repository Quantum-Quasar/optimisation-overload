# Ledger: Multi-Tenant LoRA Serving (`S-LoRA` / `Punica` / `RankCoalesce-LoRA` + `CSF-Pin`)
- **Directory:** `lora-multi-tenant-serving/`
- **Audit Section(s):** `Section 4.6, 4.2`
- **Verification Contract:** `python3 lora-multi-tenant-serving/verify.py` (`PASS`)
- **Last Updated:** Loop 7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel Alg 1: `RankCoalesce-LoRA` + `CSF-Pin`** | `[PROMISING]` | **1.69×** vs S-LoRA / **2.00×** vs Punica on H100 8B (`1824.0` vs `1080.6` vs `910.0 tok/s`, $A=1000, s=1.2$); **1.62×** vs S-LoRA on B200 70B (`449.5` vs `277.3 tok/s`, +15.4 pp hit rate); **100.0%** TTFT SLO even at $s=0.0$ | Exact FP64 parity (`5.884e-15`) | Beats S-LoRA & Punica across all $s \ge 0.8$; degrades gracefully to `1.12×–1.15×` under flat $s=0.0, A=5000$ without SLO violation |
| **Novel Alg 2: `Exact-SGMV-Ref` Segmented MBGMM** | `[PROMISING]` | **`5.884e-15`** FP64 max abs err vs merged reference (`7.994e-15` under $\pm 12\sigma$ outliers); **0%** padding waste (`3.37×–8.00×` FLOP/byte savings vs Pad-64) | Bit-exact algebraic identity (`<1e-13` FP64) | Eliminates zero-padding across $r \in \{8,16,32,64\}$; verified by Lean 4 theorem `lora_merged_additive_exact` |
| **S-LoRA Unified Paging (`MBGMM` + LRU)** | `[PROMISING]` | Scales to $A=5000$ without OOM; `+14%–19%` throughput over Punica SGMV by eliminating rank padding | Exact (`<1e-13` FP64) | Strong baseline, but LRU suffers PCIe swap thrashing when working-set adapters exceed HBM pool size |
| **Punica SGMV (Uniform `r_max=64` Padding)** | `[NOT PROMISING]` | Wastes **`3.37×–8.00×`** LoRA FLOPs/HBM bytes (`8.00×` on $r=8$, `3.96×` on Zipf $s=1.2$) | Exact (zero-padded) | Only viable when all deployed adapters share a single uniform rank $r$ |
| **Weight-Merged Static Multi-Tenant LoRA** | `[NOT PROMISING]` | Instant HBM OOM at **$A \ge 1$** (H100 70B-BF16), **$A \ge 2$** (H100 70B-FP8 & B200 70B-BF16), **$A \ge 5$** (H100 8B-BF16) | Exact | Only viable for single-tenant ($A=1$) serving where base weights are never shared |
| **Unbounded Adapter-Affinity Batching** | `[NOT PROMISING]` | Blows up p99 TTFT **`38.5×`** to **`5772.7 ms`** (`0.9%` SLO at 500 ms) under $s=0.0, A=1000$ | Exact | Unbounded wait $\mathbb{E}[W] = (B-1)A/\lambda$ starves cold adapters; requires hard wait-slack cap $\Delta_{\max}$ |
| **Naive LRU Adapter Pool Eviction** | `[NOT PROMISING]` | Collapses to **`0.0%`** HBM hit rate on cyclic $W = C+1 = 17$ working set vs **`94.12%`** (`17.0×` fewer swaps) for `CSF-Pin` | Exact | Belady/cyclic loop thrashing saturates PCIe Gen5 whenever active working set exceeds pool capacity $C$ |

## Reusable Verified Primitives (For Other Problems)
- **`Exact-SGMV-Ref` (`lora-multi-tenant-serving/exact_sgmv.py`)**: Zero-copy contiguous unified paged adapter pool + rank-bucketed segmented-gather MBGMM forward pass with `<1e-13` FP64 parity (`5.884e-15`) against merged-weight execution.
- **`CSF-Pin` Knapsack Adapter Pinning (`lora-multi-tenant-serving/serving_sim.py::compute_csf_pinned_adapters`)**: Cost-Size-Frequency utility-density pinning $u(a) = \hat{\lambda}_a (t_{\text{fixed}}/M_a + 1/BW_{\text{PCIe}})$ immune to cyclic LRU thrashing.
- **Bounded-Slack Affinity Coalescing (`lora-multi-tenant-serving/serving_sim.py`)**: Starvation-free `(adapter_id, rank_bucket)` batching with hard wait deadline $\Delta_{\max}$ capping p99 TTFT under flat distributions.
- **Lean 4 Machine-Checked Theorems (`lora-multi-tenant-serving/proofs.lean`)**: `lora_merged_additive_exact`, `shared_base_hbm_dominance`, `heterogeneous_padding_waste_bound`, `affinity_coalescing_intensity_gain`, `csf_pinning_monotonicity`, `csf_exchange_optimality`, and `cyclic_thrashing_separation` (`0 sorry`, `0 custom axioms`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Weight-merging each LoRA adapter into a dedicated copy of the base model (`W_a = W + s_a B_a A_a`) to achieve zero runtime LoRA overhead.
  - **`breaks_at`:** $A \ge 1$ on H100 80GB for Llama-3-70B-BF16 (`141.1 GB > 80 GB`), $A \ge 2$ on H100 70B-FP8 (`141.1 GB > 80 GB`) and B200 192GB 70B-BF16 (`282.2 GB > 192 GB`), and $A \ge 5$ on H100 8B-BF16 (`80.3 GB > 80 GB`). Proved formally in `shared_base_hbm_dominance`.
  - **`salvage`:** Single-adapter ($A=1$) deployments still benefit from offline merging; exact equivalence `lora_merged_additive_exact` serves as the gold numerical parity reference.
  - **`closeness`:** Only revivable when $A = 1$ (or $A \le 4$ on 8B-BF16 with H100) and zero multi-tenant scaling is required.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Uniform-rank zero-padding heterogeneous LoRA adapters ($r \in \{8, 16, 32, 64\}$) to $r_{\max} = 64$ to issue a single uniform-shape Punica SGMV kernel.
  - **`breaks_at`:** Any mixed-rank workload with $r_{\max} / \bar{r} \ge 2$: exact waste is `8.00×` for $r=8$ adapters, `4.00×` for $r=16$, `3.37×` for uniform mixed-rank, and `3.96×–4.81×` under Zipf $s \in \{1.2, 1.6\}$. Proved in `heterogeneous_padding_waste_bound`.
  - **`salvage`:** Segmented token gathering by `adapter_id` and contiguous BGMV tiling remain essential when combined with rank-bucketed unpadded `MBGMM`.
  - **`closeness`:** Viable only when all deployed tenant adapters are restricted to a single uniform rank ($r_{\max} = \bar{r}$).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Strict adapter-affinity batching with unbounded wait slack, holding requests until each adapter accumulates $B_{\text{target}} = 16$ tokens to maximize Tensor-Core arithmetic intensity.
  - **`breaks_at`:** Flat/uniform traffic ($s = 0.0$) at $A = 1000, \lambda = 400\text{ rps}$: expected wait $\mathbb{E}[W] = (B_{\text{target}}-1)A/\lambda = 37.5\text{ s}$, blowing up p99 TTFT `38.5×` to `5772.7 ms` and collapsing 500 ms TTFT SLO attainment from `100.0%` to `0.9%`.
  - **`salvage`:** Affinity grouping is highly effective once paired with a hard per-request wait-slack ceiling $\Delta_{\max} \le 15\text{ ms}$ (`RankCoalesce-LoRA`).
  - **`closeness`:** Only works without a wait cap when $A \le 10$ and arrival rate per coldest adapter exceeds $B_{\text{target}} / \text{SLO}_{\text{TTFT}}$.

- **`kind`:** `counterexample`
  - **`strategy`:** Naive LRU adapter eviction in the HBM adapter pool when total active adapters exceed HBM pool capacity $C$.
  - **`breaks_at`:** Working set $W = C + 1$ under cyclic/uniform rotation (tested $C=16, W=17, r=32$): LRU hit rate collapses to **`0.0%`** (every access evicts the next-needed adapter), whereas `CSF-Pin` achieves **`94.12%`** (`16/17`) hit rate and **`17.0×`** fewer PCIe Gen5 swaps. Proved formally in `cyclic_thrashing_separation`.
  - **`salvage`:** LRU remains useful exclusively for the unpinned dynamic tail partition (`15%–30%` of HBM pool) handling transient bursts outside the pinned hot set.
  - **`closeness`:** LRU is competitive only when active working set $W \le C$ (no capacity overflow) or under extreme locality where hot set fits entirely with zero tail interference.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `RankCoalesce-LoRA` to disaggregated Prefill/Decode clusters (routing prefill chunks by adapter affinity to warm KV + adapter pools simultaneously, composing with `disaggregated-pd-routing`).
- [ ] Quantize cold-tier host-resident LoRA adapters to FP8/INT4 over PCIe Gen5 to halve swap latency $c_{\text{swap}}(a)$ while verifying `<1e-3` perplexity drift.
- [ ] Add multi-GPU Tensor-Parallel (TP=4/8) NVLink all-gather / reduce-scatter overlap modeling for Llama-3-70B-BF16 on H100-8x nodes.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6:** `[Empirical Note — Promising]` `RankCoalesce-LoRA` (bounded-slack `(adapter_id, rank_bucket)` coalescing + `CSF-Pin` Cost-Size-Frequency pinning) achieves `1.62×–1.69×` throughput over S-LoRA Unified and `1.85×–2.00×` over Punica SGMV at $A=1000, s=1.2$ on H100-8B and B200-70B while maintaining `100.0%` TTFT SLO attainment; `Exact-SGMV-Ref` verifies `5.884e-15` FP64 parity (`proofs.lean`, 5 Lean 4 theorems, 0 sorry). See `knowledge/ledgers/lora-multi-tenant-serving.md`.
- **Section 4.2 / 4.6:** `[Empirical Note — Not Promising / Falsified]` Four multi-tenant LoRA dead ends falsified with exact thresholds: static weight merging (OOM at $A \ge 2$ on 70B), uniform `r_max=64` zero-padding (`3.37×–8.00×` FLOP/BW waste), unbounded affinity batching (`38.5×` p99 TTFT blowup at $s=0.0, A=1000$), and naive LRU pool eviction (`0.0%` vs `94.12%` hit rate at $W=C+1$). See `knowledge/ledgers/lora-multi-tenant-serving.md`.
