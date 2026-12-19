# Multi-Agent Debate Shared-Prefix Multicast KV-Cache & Consensus Early-Stopping

**Wave 34 Lab 1** — Eliminates redundant multi-agent prefill and KV-cache duplication via zero-copy shared-prefix multicast attention and Hoeffding-calibrated consensus early-stopping.

## Headline Results (`A=16` agents, `R=4` rounds, `P=4096`, `S=64`, `G=128`)

| Pathway | Total Tokens | Peak KV HBM | Token Reduction vs F1 | Accuracy / Parity |
| :--- | ---: | ---: | ---: | :--- |
| **F1: `NaiveIndependentDebate`** | 471,040 | 24.13 GB | 1.00x | 99.95% (reference) |
| **F3: `NaiveTranscriptConcatBroadcast`** | 111,616 | 1.63 GB | 4.22x | 99.95% (quadratic KV growth) |
| **F2: `UncalibratedFixedMajorityEarlyStop`** | — | — | — | **88.35%** (11.6% error inflation) |
| **Algo 1: `SharedPrefixMulticastKV`** | 13,696 | 0.92 GB | **34.39x** (26.17x KV) | Exact FP64 (`4.44e-16` err) |
| **Algo 2: `SPRTConsensusEarlyStop`** | 9,935 | 0.89 GB | **47.41x** (27.09x KV) | **99.95%** (100.0% full parity, 2.26x fewer evals) |

## Reproduction

```bash
/usr/bin/lean multi-agent-debate-kv-broadcast/proofs.lean
python3 multi-agent-debate-kv-broadcast/verify.py
pytest -q multi-agent-debate-kv-broadcast/
```
