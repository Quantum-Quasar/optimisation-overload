# Graveyard: Rejected Naive Prefill/Decode Schedulers

Every rejected design below was quantitatively falsified on the canonical 48-request bimodal chat + long-RAG workload (H100 SXM5 80GB, Llama-3-8B-BF16, `ridge_tokens = 267`) and formalized in `proofs.lean`.

## 1. Prefill-First Scheduling (vLLM Legacy)
- **Failure Mode:** Head-of-line generation stalls (`prefill_first_itl_stall_witness`).
- **Breaks At:** Any arriving prompt with length $P > B_{\max}$ (e.g., $P \in [2048, 5120]$). Processing unchunked prompts preempts all active decode batches for an entire multi-thousand-token prefill step.
- **Quantitative Impact:** **P99 ITL explodes to `627.99 ms`** (max `627.99 ms`) vs **`12.95 ms`** for `TokenBudget-ChunkPF` (**48.5x worse P99 ITL**), completely violating interactive streaming SLOs (<20–50 ms).
- **Salvage / Closeness:** Zero KV-cache reread overhead (`0` tokens reread) and high MFU (`69.7%`); viable only for offline batch inference with no ITL SLO or disaggregated Prefill/Decode clusters.

## 2. Decode-First Scheduling (Orca Priority)
- **Failure Mode:** Prefill starvation + memory-bandwidth-bound Tensor Core underutilization.
- **Breaks At:** Sustained arrival rate where active decode batches stay non-empty ($D \in [1, 64] \ll B_{\text{ridge}} = 267$). Every decode-only step pays the full `5.71 ms` HBM weight-read floor while utilizing only a tiny fraction of Tensor Core compute.
- **Quantitative Impact:** **Mean TTFT explodes to `5208.88 ms`** (P99 `10401.97 ms`) vs **`128.17 ms`** for `TokenBudget-ChunkPF` (**40.6x worse TTFT**), while throughput collapses **4.72x** (`6,633.8` vs `31,289.5 tok/s`) and Tensor Core MFU drops to **`14.9%`** (vs **`70.2%`**).
- **Salvage / Closeness:** Achieves minimal decode-only ITL (`6.41 ms` P99); useful only when decode batch size $D \ge B_{\text{ridge}}$ (`>= 267`) with negligible incoming prefill load.

## 3. Naive Tiny-Chunk Prefill (`C = 32`)
- **Failure Mode:** Quadratic KV-cache reread explosion (`tiny_chunk_reread_amplification`) + repeated weight-read tax per step (`optimal_chunk_crossover_dominates_tiny`).
- **Breaks At:** Chunk size $C \ll B_{\text{ridge}} = 267$ on long prompts ($P \in [2048, 5120]$). A single $P = 4096$ prompt splits into $m = 128$ chunks, rereading $\frac{128 \cdot 127}{2} \cdot 32 = 260,096$ KV tokens (18.1x more than $C = 512$) and forcing 128 weight-read steps.
- **Quantitative Impact:** **Total KV rereads explode 15.07x** (`4,157,120` vs `275,859` tokens), **mean TTFT collapses 55.8x** (`7149.77 ms` vs `128.17 ms`), throughput drops **6.13x** (`5,100.6` vs `31,289.5 tok/s`), and MFU collapses to **`11.4%`** (vs **`70.2%`**).
- **Salvage / Closeness:** Keeps P99 ITL ultra-low (`6.45 ms`); only reasonable if prompt lengths are all tiny ($P \le 64$).

## 4. Oversized Token Budget (`B_max = 2048`)
- **Failure Mode:** Diminishing MFU returns past $B_{\text{ridge}}$ while reintroducing prefill-induced ITL stalls.
- **Breaks At:** $B_{\max} \ge 4 \cdot B_{\text{ridge}}$ (`B_max = 2048` on H100 where `ridge_tokens = 267`). Once $B_{\max} \ge 512$, the step is already firmly compute-bound (`70.2%` MFU), so quadrupling the budget adds linear latency with virtually zero MFU gain.
- **Quantitative Impact:** Inflates **P99 ITL by 3.75x** (`48.50 ms` vs `12.95 ms` at `B_max = 512`, breaching a 30 ms interactive SLO) in exchange for only **+0.70% throughput** (`31,507.5` vs `31,289.5 tok/s`).
- **Salvage / Closeness:** Cuts KV rereads to `76,310` tokens; acceptable only when interactive ITL SLOs are relaxed to `>= 60 ms`.
