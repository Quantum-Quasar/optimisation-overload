# Token-Budgeted Stall-Free Chunked Prefill Scheduler (`TokenBudget-ChunkPF`)

**Wave 25 Research Lab** — Co-scheduling active decode batches with bounded prefill chunks under a strict per-iteration token budget $B_{\max}$ (Sarathi-Serve style) to strictly bound P99 Inter-Token Latency (ITL) while maximizing Tensor Core arithmetic intensity on H100 SXM5.

## 1. Technical Overview

In mixed prefill + decode LLM serving on an H100 SXM5 80GB (`Llama-3-8B-BF16`, compute-memory ridge point $B_{\text{ridge}} = 267$ tokens):
- **Prefill-First (vLLM legacy)** achieves high MFU (`69.7%`) but freezes active decodes behind unchunked long prompts ($P \in [2048, 5120]$), causing **`627.99 ms` P99 ITL** stalls.
- **Decode-First (Orca)** protects ITL (`6.41 ms`) but runs memory-bound decode-only batches (`14.9%` MFU) and starves incoming prefills (**`5208.88 ms` mean TTFT**).
- **Naive Tiny-Chunk (`C = 32`)** avoids stalls (`6.45 ms`) but triggers quadratic KV-cache reread amplification (**`4,157,120` KV tokens reread**) and weight-read overhead (**`7149.77 ms` TTFT**, **`11.4%` MFU**).
- **`TokenBudget-ChunkPF` ($B_{\max} = 512$)** reserves 1 token per active decode request $D$ first (guaranteeing stall-free decode progress) and fills the remaining budget $C = B_{\max} - D$ with bounded prefill chunks, piggybacking decode tokens onto compute-bound prefill steps while strictly capping step latency.

## 2. Verified Metrics Table (48-Request Bimodal Chat + Long-RAG Trace, H100 SXM5)

| Policy | Budget $B_{\max}$ | Mean TTFT (ms) | P99 ITL (ms) | Max ITL (ms) | Throughput (tok/s) | Mean MFU | KV Reread Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Prefill-First (vLLM legacy) | unchunked | 105.69 | **627.99** | 627.99 | 31,046.4 | 69.7% | 0 |
| Decode-First (Orca) | decode-prio | **5208.88** | 6.41 | 6.41 | 6,633.8 | 14.9% | 0 |
| Naive Tiny-Chunk (`C=32`) | 32 | **7149.77** | 6.45 | 6.46 | 5,100.6 | 11.4% | **4,157,120** |
| Oversized Budget (`B=2048`) | 2048 | 122.42 | **48.50** | 48.51 | 31,507.5 | 70.7% | 76,310 |
| **`TokenBudget-ChunkPF`** | **512** | **128.17** | **12.95** | **13.08** | **31,289.5** | **70.2%** | **275,859** |

- **48.5x lower P99 ITL** than Prefill-First (`12.95 ms` vs `627.99 ms`), while **exceeding** Prefill-First throughput (`31,289.5` vs `31,046.4 tok/s`).
- **40.6x faster TTFT** and **4.72x higher throughput** than Decode-First (`128.17 ms` vs `5208.88 ms`, `70.2%` vs `14.9%` MFU).
- **15.07x fewer KV rereads**, **55.8x faster TTFT**, and **6.13x higher throughput** than Naive Tiny-Chunk (`C=32`).

## 3. Lean 4 Pure `Init` Theorem Inventory (`proofs.lean`, 10 Theorems, 0 `sorry`, 0 `Mathlib`)

1. `strict_itl_upper_bound` — Exact step ITL upper bound under token budget $D + C \le B_{\max}$.
2. `piggyback_decode_free_ride` — Zero added linear-projection latency when $(D + C) \cdot c_{\text{tok}} \le t_{\text{mem}}$.
3. `piggyback_saves_weight_read` — Co-scheduling strictly saves one full weight-read time $t_{\text{mem}}$.
4. `kv_reread_exact_sum` — Exact closed form $2 \cdot \text{kvRereadTokens}(m, C) = m(m - 1)C$.
5. `kv_reread_quadratic_upper_bound` — Quadratic bound $2 C \cdot \text{kvRereadTokens}(m, C) \le P^2$.
6. `tiny_chunk_reread_amplification` — Splitting a prompt into $k \ge 2$ times more chunks strictly increases KV rereads.
7. `prefill_first_itl_stall_witness` — Unchunked prompt $P > B_{\max}$ strictly violates the chunked ITL bound.
8. `optimal_chunk_crossover_dominates_tiny` — Doubling chunk size $C \to 2C$ strictly reduces total prefill overhead.
9. `chunk_budget_monotonicity` — Exact budget conservation $D + (B_{\max} - D) = B_{\max}$ and monotonicity in $D$.
10. `stall_free_decode_progress` — Guaranteed strictly positive decode progress every step with zero starvation.

## 4. Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/chunked-prefill-stall-free-scheduler

# 1. Verify pure Lean 4 Init proofs
/home/spark/.elan/bin/lean proofs.lean

# 2. Run full verification suite
python3 verify.py

# 3. Run pytest test suite
python3 -m pytest -q
```
