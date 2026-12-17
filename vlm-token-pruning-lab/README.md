# VLM Visual Token Pruning Lab (`vlm-token-pruning-lab/`)

Algorithmic and systems benchmark studying Vision-Language Model (VLM) visual token compression under **Dense OCR / Chart-Value Needles**, **Multi-Turn Background VQA Stress**, and **Standard Natural-Image Salient VQA** across $24\times 24$ ($576$ patches) and $48\times 48$ ($2304$ patches) ViT grids and retention ratios $R \in \{10\%, 25\%, 50\%, 75\%\}$.

## Implemented Methods
1. **`full`**: Unpruned baseline ($R=100\%$).
2. **`fastv`**: Early-layer ($K=2$) LLM attention-based visual token pruning (models layers $1..K$ full prefill/KV + FlashAttention score-extraction overhead).
3. **`visionzip`**: Pre-LLM CLS-dominant selection ($85\%$ of budget) + contextual merging of non-dominant patches ($15\%$).
4. **`sieve`**: Pre-LLM cross-modal query-aware + residual-energy selection (irreversible Turn-1 eviction).
5. **`tome`**: Progressive bipartite soft Token Merging inside ViT layers (tracks distinct-digit merge collisions and cosine fidelity).
6. **`naive_laplacian_hf_sieve`** *(ablation dead end)*: Naive 4-neighbor Laplacian edge-contrast anchors + SIEVE.
7. **`hf_anchor_sieve`** *(novel hybrid 1)*: **5×5 Window-Novelty High-Frequency Anchors** (suppressing repetitive borders/body text while isolating tiny 1–4 patch OCR needles) + uniform spatial-coverage anchors + query-aware SIEVE with a strict no-merge guard.
8. **`reversible_kv_vit_reprefill`** *(novel hybrid 2)*: Turn-1 SIEVE pruning + Tier-2 CPU offload of **pre-LLM ViT patch embeddings** ($64.0\times$ smaller than full 32-layer GQA LLM KV cache) + lightweight GPU-resident routing keys for selective Turn-2 rehydration.
9. **`hf_reversible_hybrid`** *(combined breakthrough)*: `hf_anchor_sieve` on Turn 1 + `reversible_kv_vit_reprefill` on Turn 2.

## Quick Reproduction
```bash
cd vlm-token-pruning-lab
python3 -m src.benchmark   # Runs full deterministic sweep -> results/benchmark_results.json
pytest -v                  # Runs 14 deterministic verification & dead-end tests
```

## Key Verified Results ($48\times 48 = 2304$ patches, 5-seed mean, 7B-class GQA VLM)

### Aggressive Compression ($R = 10\%$)
| Method | LLM FLOPs Cut | HBM KV Cut | Turn-1 OCR Surv | Turn-2 BG Surv | Turn-2 Rel L2 | Turn-2 Rehyd |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` ($100\%$) | 0.0% | 0.0% | 100.0% | 100.0% | 0.000 | 0.00 ms |
| `fastv` ($K=2$) | 82.5% | 84.4% | 0.0% | 0.0% | 1.860 | 0.00 ms |
| `visionzip` | 88.1% | 90.0% | 1.0% | 0.0% | 0.372 | 0.00 ms |
| `sieve` (irrev.) | 88.1% | 90.0% | 0.0% | 0.0% | 1.873 | 0.00 ms |
| `tome` | 88.1% | 90.0% | 45.0% | 100.0% | 0.011 | 0.00 ms |
| `naive_laplacian_hf_sieve` | 88.1% | 90.0% | 0.0% | 100.0% | 1.159 | 0.00 ms |
| `hf_anchor_sieve` | 88.1% | 90.0% | **100.0%** | 100.0% | 1.167 | 0.00 ms |
| `reversible_kv_vit_reprefill` | 88.1% | 89.8% | 0.0% | **100.0%** | 0.928 | 5.25 ms |
| **`hf_reversible_hybrid`** | **88.1%** | **89.8%** | **100.0%** | **100.0%** | **0.877** | **5.25 ms** |

### Moderate Compression ($R = 25\%$)
| Method | LLM FLOPs Cut | HBM KV Cut | Turn-1 OCR Surv | Turn-2 BG Surv | Natural Mass Ret | Turn-2 Rehyd |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fastv` ($K=2$) | 69.2% | 70.3% | 30.0% | 0.0% | 99.9% | 0.00 ms |
| `visionzip` | 74.0% | 75.0% | 2.0% | 0.0% | 100.0% | 0.00 ms |
| `sieve` (irrev.) | 74.0% | 75.0% | 99.0% | 35.0% | 99.9% | 0.00 ms |
| `tome` | 74.0% | 75.0% | 100.0% | 100.0% | 99.0% | 0.00 ms |
| `naive_laplacian_hf_sieve` | 74.0% | 75.0% | 3.0% | 100.0% | 90.3% | 0.00 ms |
| **`hf_reversible_hybrid`** | **74.0%** | **74.8%** | **100.0%** | **100.0%** | **93.3%** | **5.25 ms** |

## Repository Layout
- `src/workloads.py`: Deterministic 2D ViT patch-grid stress-test generator.
- `src/cost_model.py`: Analytical 7B-class VLM prefill FLOPs, HBM/CPU KV memory, and PCIe Gen5 rehydration latency model.
- `src/methods.py`: Implementations of all 9 pruning/merging/hybrid pathways + exact attention-mass and needle-survival evaluators.
- `src/benchmark.py`: End-to-end deterministic sweep across grids, workloads, and retention ratios.
- `tests/test_vlm_pruning.py`: 14 fast deterministic verification tests (`pytest -v`).
- `claim.json`: Machine-readable verification contract.
