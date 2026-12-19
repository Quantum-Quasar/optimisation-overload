# `ring-attention-load-balance-causal` (`ZigZag-RingCausal`)

**Wave 22 Research Lab** — Exact FLOP load balancing for causal Ring-Attention under both single-document and heterogeneous packed-sequence workloads across `N = 8..128` GPUs and `L = 32K..1M` context lengths, with double-buffered KV ring P2P overlap.

## Technical Overview
1. **Per-Document Exact ZigZag (`L_d >= 2·N·B_min`):** Splits each long document into `2N` chunks and assigns symmetric pair `(r, 2N - 1 - r)` to GPU `r`, yielding identical exact causal work `(2r + 1) + (2(2N - 1 - r) + 1) = 4N` half-blocks on every GPU (`1.0000×` balance).
2. **LPT Quadratic-FLOP Bin-Balancing for Packed Short Docs:** Keeps short/medium packed documents 100% local on their assigned GPU (eliminating cross-GPU KV ring P2P traffic for local docs) while balancing total `L_d²` work across all `N` GPUs to within `< 1.04×`.
3. **Async Double-Buffered KV Ring Overlap:** Overlaps the `N - 1` P2P ring transfers of ring-split KV shards behind attention compute (`100.0%` hidden on single-doc across `N=8..128`, `72.1%–100.0%` hidden on heterogeneous packed batches).

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`)
**9 theorems** in pure Lean 4 core (`Init` only — zero `import Mathlib`, zero `sorry`, zero custom axioms):
1. `causal_prefix_sum_eq_sq` — Exact induction proof `∑_{c=0}^{m-1} (2c + 1) = m²`.
2. `causal_total_flop_conservation` — Exact total FLOP conservation `sumChunkWork (2N) = 4N² = N·(4N)`.
3. `zigzag_chunk_pair_exact_balance` — Every GPU `r < N` gets exact causal work `4N`.
4. `zigzag_zero_imbalance_all_ranks` — Exact pairwise equality `zigzagWork N r1 = zigzagWork N r2`.
5. `naive_contiguous_imbalance_and_2x_bound` — Bottleneck `8N - 4` satisfies `4N < 8N - 4 < 2·(4N)` and `(2N - 1)×` max/min rank skew.
6. `striped_two_stripe_strictly_between_zigzag_and_contiguous` — `4N < 6N - 2 < 8N - 4` for all `N >= 2`.
7. `comm_compute_overlap_zero_stall` — Exact `(N - 1)·t_comm` cycle savings when `t_comm <= t_comp`.
8. `overlap_roofline_sufficiency` — Algebraic roofline sufficiency and monotonicity in `L / N`.
9. `fine_stripe_overhead_regime_inversion` — Proves over-striping loses whenever `S·c_oh > delta`.

## Verified Metrics (`sim.py` / `verify.py`)

### Single-Document Causal Ring-Attention (`N=8..128`, `L=32K..1M`)
| `N` | `L` | Naive Imb | Striped Imb | `ZigZag` Imb | Naive (`ms`) | Striped (`ms`) | `ZigZag` (`ms`) | vs Naive | vs Striped | Comm Hidden |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8` | `32K` | `1.8750×` | `1.2188×` | **`1.0000×`** | `5.498` | `3.755` | **`2.947`** | **`1.865×`** | **`1.274×`** | `100.0%` |
| `8` | `128K` | `1.8750×` | `1.2188×` | **`1.0000×`** | `87.961` | `59.500` | **`46.927`** | **`1.874×`** | **`1.268×`** | `100.0%` |
| `16` | `128K` | `1.9375×` | `1.2344×` | **`1.0000×`** | `45.446` | `30.189` | **`23.471`** | **`1.936×`** | **`1.286×`** | `100.0%` |
| `32` | `256K` | `1.9688×` | `1.2422×` | **`1.0000×`** | `92.359` | `60.759` | **`46.927`** | **`1.968×`** | **`1.295×`** | `100.0%` |
| `64` | `512K` | `1.9844×` | `1.2461×` | **`1.0000×`** | `186.184` | `121.899` | **`93.840`** | **`1.984×`** | **`1.299×`** | `100.0%` |
| `128` | `1M` | `1.9922×` | `1.2480×` | **`1.0000×`** | `373.834` | `244.178` | **`187.665`** | **`1.992×`** | **`1.301×`** | `100.0%` |

### Heterogeneous Packed-Sequence Causal Ring-Attention (`N=8..128`, `L=32K..1M`)
| `N` | `L` | Naive Imb | Striped Imb | `ZigZag` Imb | Naive (`ms`) | Striped (`ms`) | `ZigZag` (`ms`) | vs Naive | vs Striped | Comm Hidden |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8` | `32K` | `2.3105×` | `1.2834×` | **`1.0395×`** | `1.833` | `1.097` | **`0.839`** | **`2.183×`** | **`1.307×`** | `100.0%` |
| `8` | `128K` | `2.4758×` | `1.3226×` | **`1.0017×`** | `29.320` | `16.328` | **`11.878`** | **`2.468×`** | **`1.375×`** | `100.0%` |
| `16` | `128K` | `3.2246×` | `1.3708×` | **`1.0383×`** | `19.058` | `10.730` | **`7.976`** | **`2.389×`** | **`1.345×`** | `75.9%` |
| `32` | `256K` | `3.3778×` | `1.4408×` | **`1.0213×`** | `39.582` | `21.630` | **`16.090`** | **`2.460×`** | **`1.344×`** | `73.8%` |
| `64` | `512K` | `3.4549×` | `1.4765×` | **`1.0105×`** | `80.631` | `43.398` | **`32.313`** | **`2.495×`** | **`1.343×`** | `72.7%` |
| `128` | `1M` | `3.5559×` | `1.4820×` | **`1.0052×`** | `165.660` | `86.912` | **`64.789`** | **`2.557×`** | **`1.341×`** | `72.1%` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
python3 sim.py
```
