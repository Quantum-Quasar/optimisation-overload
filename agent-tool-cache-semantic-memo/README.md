# `agent-tool-cache-semantic-memo`

Semantic-hash memoization & TTL-bounded deterministic tool-result caching with write-barrier epoch invalidation for multi-turn coding/research agent fleets.

## Pathways Tested
- **Algo 1 (`Canonical-SemHash-TTL-Cache`)**: Canonical argument normalization + 5-bit SimHash semantic bucketing ($\tau = 0.90$) + per-tool TTL + strict mutation bypass.
- **Algo 2 (`Epoch-Versioned-SemMemo`)**: Adds atomic per-module write-barrier epoch invalidation + 1-bit multi-probe SimHash ($\tau = 0.91$) + tightened external-CI TTL.
- **F1 (`Exact-String-NoTTL-Cache`)**: Naive raw-string cache without normalization, TTL, or write invalidation.
- **F2 (`Aggressive-Unbounded-SemCache`)**: Low threshold ($\tau = 0.38$) without TTL or mutation guard.
- **F3 (`No-Cache-Direct-Fleet`)**: Uncached direct execution baseline.

## Headline Results (2,400 multi-turn agent tool calls)
| Pathway | Exact Hit Rate | Latency Reduction | Cost Reduction | Workspace Stale | Total Stale | Sem FP | Mut Violations | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Algo 1: `Canonical-SemHash-TTL-Cache`** | 45.2% | 65.1% | 71.1% | 347 | 420 | **0** | **0** | `[PROMISING]` |
| **Algo 2: `Epoch-Versioned-SemMemo`** | **53.2%** | **57.8%** | **64.8%** | **0** | **37** | **0** | **0** | `[PROMISING]` |
| F1: `Exact-String-NoTTL-Cache` | 21.4% | 39.8% | 42.1% | 361 | 427 | 0 | 0 | `[NOT PROMISING]` |
| F2: `Aggressive-Unbounded-SemCache` | 39.8% | 92.0%* | 93.6%* | 640 | 863 | **235** | **137** | `[NOT PROMISING]` |
| F3: `No-Cache-Direct-Fleet` | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0 | `[NOT PROMISING]` |

*\*F2 savings are invalid due to 1,235 corrupted/skipped tool executions.*

## Reproduction
```bash
/usr/bin/lean agent-tool-cache-semantic-memo/proofs.lean
python3 agent-tool-cache-semantic-memo/verify.py
pytest -q agent-tool-cache-semantic-memo/
```
