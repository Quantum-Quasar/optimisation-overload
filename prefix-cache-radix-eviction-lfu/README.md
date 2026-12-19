# Radix-Tree Prefix Cache Hybrid LRU/LFU Eviction (`prefix-cache-radix-eviction-lfu`)

**Wave 76 — Inference Serving, Caching & Scheduling**

## Problem Statement
Multi-turn LLM agent workloads combine shared hot system/tool prefixes, active conversational trajectories, dead historical sessions ("frequency fossils"), and periodic one-shot long RAG scans. Pure LRU is thrashed by RAG scans, pure undecayed LFU is poisoned by dead sessions, and flat block LRU creates interior "Swiss-cheese" prefix holes.

## Pathways Tested
1. **`Radix-Decayed-LFU-LRU` (Novel 1):** Leaf-first radix eviction scored by `decayed_freq / (age + tau)` with periodic half-life decay.
2. **`Subtree-Cost-Aware-Radix-Pin` (Novel 2):** Extends Novel 1 with ancestor-weighted hit propagation, decay-demoted protected tiering, and a one-shot scan-admission filter.
3. **D1 `Pure-LRU-Leaf`:** Pure recency leaf eviction (thrashed by one-shot RAG scans).
4. **D2 `Pure-LFU-Undecayed`:** Pure frequency leaf eviction without decay (frequency fossilization).
5. **D3 `Flat-Hash-Block-LRU-NoRadix`:** Tree-unaware flat block LRU (creates interior Swiss-cheese holes).

## Headline Quantitative Results (`H100-80GB-RadixKV-Agent`, 160 pages, seed=7601)
| Policy | Prefix Hit Rate | Hot Agent Hit | New Active Hit | Prefill Latency | Swiss-Cheese Holes | Max FP64 KV Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Subtree-Cost-Aware-Radix-Pin`** | **76.44%** | **85.92%** | **83.82%** | **642.6 ms** | **0** | `0.0e+00` |
| **`Radix-Decayed-LFU-LRU`** | **75.31%** | **84.35%** | **82.18%** | **673.2 ms** | **0** | `0.0e+00` |
| D1 `Pure-LRU-Leaf` | 71.32% | 80.82% | 74.75% | 782.1 ms | 0 | `0.0e+00` |
| D2 `Pure-LFU-Undecayed` | 62.05% | 76.52% | 54.45% | 1035.0 ms | 0 | `0.0e+00` |
| D3 `Flat-Hash-Block-LRU-NoRadix` | 67.46% | 78.26% | 66.89% | 887.4 ms | 174 | `0.0e+00` |

## Reproduction
```bash
/usr/bin/lean prefix-cache-radix-eviction-lfu/proofs.lean
python3 prefix-cache-radix-eviction-lfu/verify.py
pytest -q prefix-cache-radix-eviction-lfu/
```
