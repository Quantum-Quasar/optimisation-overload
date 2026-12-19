# Graveyard: Rejected Naive ANN Graph & SSD I/O Designs

All failure modes below are deterministically reproduced by `sim.py` (`seed=42`, `N_sim=2500`, `dim=128`, `Q=60`, scaled to `100M` 1024-dim vectors on a `256 GB` RAM host with `85 us` base NVMe 4KB reads) and asserted in `verify.py` / `test_quantgraph.py`.

---

## 1. `[NOT PROMISING]` Full-FP32 In-RAM HNSW (`full_fp32_hnsw`)
- **Idea:** Keep all FP32 vectors (`4096 B/vec` at `d=1024`) and full HNSW adjacency lists (`256 B/vec`) resident in host RAM for zero-SSD-I/O search.
- **Why it breaks (`breaks_at`):** Memory footprint scales linearly at `4352 B/vec`, crossing the `256 GB` single-node RAM ceiling at `N = 58.8M` vectors and hitting `435.2 GB` at `100M` vectors (**OOM**, formalized in `billion_scale_ram_feasibility`).
- **Verified quantitative failure:**
  - `RAM@100M = 435.2 GB` (`1.70x` over the `256 GB` host budget → **OOM**; `17.0x` larger than `QuantGraph-DiskANN`'s `25.6 GB`).

---

## 2. `[NOT PROMISING]` No-Rerank Compressed PQ/RaBitQ (`no_rerank_pq`, `L_rerank = 0`)
- **Idea:** Run in-RAM 2-bit RaBitQ/PQ graph search and return the top-10 compressed candidates directly without any NVMe FP32 reranking (`0` SSD I/Os).
- **Why it breaks (`breaks_at`):** While latency is tiny (`0.038 ms`) and RAM is safe (`25.6 GB`), 2-bit quantization distortion scrambles fine-grained distance ordering among the top-50 close neighbors, collapsing Recall@10 well below the `0.90` production SLA.
- **Verified quantitative failure:**
  - `Recall@10 = 0.5250` (`-0.3750` recall cliff vs `QuantGraph-DiskANN`'s `0.9000`; fails `>= 0.90` SLA).

---

## 3. `[NOT PROMISING]` Naive Synchronous SSD DiskANN (`naive_sync_diskann`, `W_beam = 1`)
- **Idea:** Store vectors and graph on NVMe and issue one synchronous 4KB SSD read per greedy graph hop (`W_beam = 1`).
- **Why it breaks (`breaks_at`):** At `efSearch = 112`, greedy graph traversal executes `113.9` sequential NVMe round-trips (`85 us` each), hitting a hard I/O latency wall of `9.716 ms` per query despite identical `25.6 GB` RAM usage.
- **Verified quantitative failure:**
  - `Latency = 9.716 ms` (`15.02x` slower than `QuantGraph-DiskANN`'s `0.647 ms`).
  - `IO_rounds = 113.9` (`19.0x` more NVMe rounds than `QuantGraph-DiskANN`'s `6.0`).
  - `Recall@10/ms = 0.098` (`14.23x` worse efficiency than `QuantGraph-DiskANN`'s `1.391`).

---

## 4. `[NOT PROMISING]` Over-Wide Async Beam (`overwide_beam_diskann`, `W_beam = 64, L_rerank = 256`)
- **Idea:** Maximize recall by expanding `efSearch = 256` and issuing `W_beam = 64` concurrent NVMe reads across `L_rerank = 256` pages.
- **Why it breaks (`breaks_at`):** Pushing NVMe queue depth past `QD = 16` triggers SSD controller contention (`3.7x` per-round latency inflation at `W_beam = 64`) and reads `5.33x` more SSD pages (`256` vs `48`), more than doubling query latency (`1.357 ms`) for diminishing tail recall gains.
- **Verified quantitative failure:**
  - `Latency = 1.357 ms` (`2.10x` slower than `QuantGraph-DiskANN`'s `0.647 ms`).
  - `Recall@10/ms = 0.735` (`-47.2%` lower efficiency vs `QuantGraph-DiskANN`'s `1.391`).
