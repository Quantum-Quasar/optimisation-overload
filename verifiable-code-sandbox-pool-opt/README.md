# `verifiable-code-sandbox-pool-opt/`

**Wave 47 Research Lab** — High-throughput microVM / Firecracker container pooling & dependency-cached test execution for 100K-rollout/min code-RLVR training.

## Problem Statement
Code-RLVR at frontier scale requires verifying $\ge 100{,}000$ untrusted LLM code rollouts per minute ($1{,}666.7$ rollouts/s) without cross-rollout state contamination, memory explosion, or cold-start container bottlenecks.

## Algorithms & Baselines
- **Novel Algorithm 1 (`Prewarmed-Snapshot-MicroVM-Pool`)**: Copy-on-Write (CoW) Firecracker memory-snapshot restore (`8 ms`) + Little's-Law watermark replenishment (`W_low = 21` warm VMs).
- **Novel Algorithm 2 (`ContentAddressed-DepCache-SmithsOrder`)**: SHA-256 content-addressed read-only overlayfs dependency cache + Smith's-rule ($\min c_i / q_i$) exact fail-fast unit test scheduling.
- **Falsified Baselines**: F1 (cold-start container + fresh `venv`), F2 (unisolated shared-process `exec()` pool), F3 (static full-suite sequential execution without dep cache).

## Headline Results
| Metric | Algo 1 + Algo 2 | Falsified Baseline | Gain |
| :--- | :---: | :---: | :---: |
| Sustained throughput (128 vCPUs) | `192,000 rpm` | `8,910 rpm` (F1) | **21.55x** |
| 128-VM RAM footprint | `2,560 MB` | `35,072 MB` (no CoW) | **13.7x** |
| Cross-rollout contamination | `0.0%` | `19.05%` (F2) | **Exact isolation** |
| Mean dep+test latency | `41.38 ms` | `247.0 ms` (F3) | **5.97x** |
| Fail-fast verdict mismatches | `0 / 3,000` | — | **Bit-exact** |

## Reproduction
```bash
/usr/bin/lean verifiable-code-sandbox-pool-opt/proofs.lean
python3 verifiable-code-sandbox-pool-opt/verify.py
pytest -q verifiable-code-sandbox-pool-opt/
```
