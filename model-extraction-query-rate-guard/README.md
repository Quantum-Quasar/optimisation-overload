# Model Extraction Query-Rate & Logit-Perturbation Guard (`model-extraction-query-rate-guard/`)

Information-theoretic query-budget accounting and argmax-preserving logit perturbation defenses against black-box model distillation/extraction attacks.

## Pathways Tested
1. **Novel Algorithm 1 (`InfoBudget-FisherLogitGuard`)**: Arg-max-preserving logit quantization + margin capping + cumulative per-tenant MI accounting (`32.0x` per-query capacity reduction: `256 -> 8` bits/query, `0.00%` benign top-1 accuracy loss, drops attacker student fidelity `89.60% -> 47.20%`).
2. **Novel Algorithm 2 (`Adaptive-OOD-EntropyTarpit`)**: Sequential SPRT detector over query OOD Mahalanobis score; benign ID traffic incurs `0.0000 nats` KL distortion and `0.00%` top-1 accuracy loss, while OOD extraction probes trigger tarpit mode at query `2` and slash attacker fidelity to `28.80%`.
3. **Falsified Dead End F1 (`Isotropic-Gaussian-LogitNoise`)**: Small noise ($\sigma = 0.25$) is broken by $M=16$ repeated-query averaging (`90.00%` attacker fidelity); large noise ($\sigma = 2.5$) destroys benign utility (`53.20%` top-1 accuracy loss).
4. **Falsified Dead End F2 (`Static-QPS-Cap-Only`)**: Static per-key QPS cap serving raw FP32 logprobs is bypassed `10.0x` by $S=10$ Sybil accounts and yields `89.60%` student fidelity.

## Headline Verified Results (`seed=20261218`)
| Pathway | Channel Cap (bits/q) | Benign Top-1 Loss | Benign KL (nats) | Attacker Fidelity |
| :--- | :---: | :---: | :---: | :---: |
| **Undefended API (FP32 Top-8)** | `256.0` | `0.00%` | `0.0000` | `89.60%` |
| **Algo 1: `InfoBudget-FisherLogitGuard`** | **`8.0` (32x)** | **`0.00%`** | — | **`47.20%`** |
| **Algo 2: `Adaptive-OOD-EntropyTarpit`** | Adaptive (`8.0` OOD) | **`0.00%`** | **`0.0000`** | **`28.80%`** |
| **F1a: `IsotropicNoise` ($\sigma=0.25, M=16$)** | Unbounded | `~0%` | `>0` | `90.00%` (broken) |
| **F1b: `IsotropicNoise` ($\sigma=2.5$)** | Reduced | **`53.20%`** (broken) | High | — |
| **F2: `Static-QPS-Cap-Only` ($S=10$ Sybils)** | `256.0` (`10x` rate) | `0.00%` | `0.0000` | `89.60%` (broken) |

## Reproduction
```bash
/usr/bin/lean model-extraction-query-rate-guard/proofs.lean
python3 model-extraction-query-rate-guard/verify.py
pytest -q model-extraction-query-rate-guard/
```
