# Graveyard: Rejected 1M-Context LLM Serving Designs

All failure modes below are deterministically reproduced by `sim.py` (`seed=42`, 64× H100-80GB cluster, Llama-3-70B-class GQA model, `output_tokens=1024`, TPOT SLO = `50 ms`) and asserted in `verify.py` / `test_million_context_serving.py`.

---

## 1. `[NOT PROMISING]` Colocated BF16 Naive (`colocated_bf16_naive`)
- **Idea:** Run prefill and decode on the same GPU pool using uncompressed BF16 KV caches without chunked prefill, prefix caching, or speculative decoding.
- **Why it breaks (`breaks_at`):** Two compounding cliffs:
  1. **Head-of-Line TPOT Explosion (`L >= 32K`):** Unchunked multi-second prefill stalls active decode batches, pushing TPOT to `678.76 ms` at 32K and `4547.71 ms` at 128K (`>90x` above the `50 ms` TPOT SLO).
  2. **HBM OOM Cliff (`L = 1M`):** A single 1M-token unpaged BF16 KV cache requires `343.6 GB` (`463.9 GB` with reservation/fragmentation overhead), exceeding the `436 GB` usable KV HBM on an 8-GPU node.
- **Verified quantitative failure:** `SLO = 0.0%`, `Goodput = 0.000 rps` across all 4 context lengths (`32K, 128K, 512K, 1M`), **OOM** at `1M`.

---

## 2. `[NOT PROMISING]` Static 50/50 Disaggregated BF16 (`disagg_bf16_static`, `32P/32D`)
- **Idea:** Disaggregate prefill and decode equally (`32` prefill GPUs / `32` decode GPUs) with Ring-CP, while keeping uncompressed BF16 KV caches and no speculative decoding.
- **Why it breaks (`breaks_at`):** Isolates TPOT cleanly at `32K` (`2.680 rps`, `99.7%` SLO), **but**:
  - At `128K–512K`, missing prefix-cache retention (evicted by huge BF16 KV footprints) and a fixed `32P/32D` split push TTFT past the SLO (`11.21s > 8.0s` at `128K`, `40.30s > 35.0s` at `512K`), collapsing SLO attainment to `1.1%` (`128K`) and `19.1%` (`512K`).
  - At `1M`, BF16 KV (`343.6 GB/seq`) hits **OOM** (`Goodput = 0.000 rps`).
- **Verified quantitative failure:** `Goodput = 0.004 rps` at 128K (`255x` worse than `MillionCtx-DisaggOpt`), `0.007 rps` at 512K (`13.0x` worse), and **OOM** at `1M`.

---

## 3. `[NOT PROMISING]` Colocated Chunked Prefill + INT2-KV (`colocated_chunked_int2`)
- **Idea:** Adopt INT2-KV (`45.5 GB/seq` at `1M`), prefix caching, and `4096`-token chunked prefill on a unified colocated pool without disaggregation or speculative decoding.
- **Why it breaks (`breaks_at`):** Solves 1M HBM feasibility, **but** at `128K–1M` contexts a single `4096`-token prefill chunk still attends over `64K–512K` cached keys, injecting `88.75 ms` (128K), `190.44 ms` (512K), and `311.00 ms` (1M) TPOT spikes (`>6x` over the `50 ms` TPOT SLO). Simultaneously, restricting Ring-CP to a single 8-GPU colocated node leaves 1M TTFT at `292.02s` (`3.4x` over the `85s` SLO).
- **Verified quantitative failure:** `SLO = 1.7%` (`0.011 rps`) at `128K`; `SLO = 0.0%` (`0.000 rps`) at `512K` and `1M`.

---

## 4. `[NOT PROMISING]` Under-Provisioned Prefill Pool at 1M (`N_P <= 24, N_D >= 40`)
- **Idea:** Keep a decode-heavy pool ratio (`8P/56D`, `16P/48D`, or `24P/40D`) when serving `1M`-token prompts.
- **Why it breaks (`breaks_at`):** At `1M` context, quadratic attention FLOPs (`O(L^2)`) require `CP >= 32–40` to meet the `85s` TTFT SLO. With `N_P <= 24`, TTFT blows up to `98.30s` (`24P`), `146.88s` (`16P`), and `292.60s` (`8P`), stranding the decode pool idle while SLO attainment collapses to `18.6% -> 0.0%`.
- **Verified quantitative failure:** `Goodput = 0.002 rps` (`24P/40D`) and `0.000 rps` (`<=16P`) vs `0.024 rps` (`99.7%` SLO) at the optimal `56P/8D` (`CP=40`) split.
