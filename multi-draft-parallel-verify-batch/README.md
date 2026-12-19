# Batched Heterogeneous-Draft Speculative Verification

Wave 54 research lab studying shared-target-pass speculative verification across $B=24$ concurrent user sessions with heterogeneous draft acceptance rates ($\alpha \in \{0.88, 0.62, 0.25\}$) under HBM weight-load floors and Tensor Core compute ridge budgets ($M_{\text{ridge}}=160$).

## Tested Pathways

- **`Dynamic-MarginalYield-Waterfill` (Novel, `[PROMISING]`)**: Concave water-filling allocator assigning draft tokens greedily to highest marginal acceptance probability $\alpha_i^{k_i+1}$ up to $M_{\text{ridge}}$, packed with zero padding into one shared target forward pass (`TVD = 0`).
- **`Ragged-HeteroK-RidgePacked-Verify` (Novel, `[PROMISING]`)**: Acceptance-calibrated per-session $k_i^* \in \{6, 3, 1\}$ ragged-packed into one shared target forward pass (`104 ≤ 160` tokens).
- **`Uniform-MaxK-Padded-Verify` (`[NOT PROMISING]`)**: Uniform $K=7$ across all sessions — overflows $M_{\text{ridge}}$ (`192 > 160`) and wastes `61.4%` of verified tokens.
- **`Serialized-PerClass-Verify` (`[NOT PROMISING]`)**: Separate target pass per session class — triples HBM weight reads and performs *worse* than non-speculative AR decode.
- **`NoSpec-Autoregressive-Batch` (`[NOT PROMISING]`)**: Standard $K=0$ AR decode — HBM-bandwidth starved.

## Headline Quantitative Results ($B=24$ Sessions, 120 Steps, Seed 42)

| Policy | Throughput (tok/s) | Tok / Step | Step Latency | Waste Ratio | TVD vs Exact |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Dynamic-MarginalYield-Waterfill` | **3,479.9** | **74.61** | 21.44 ms | 37.8% | `5.6e-17` |
| `Ragged-HeteroK-RidgePacked-Verify` | 3,437.1 | 67.88 | **19.75 ms** | **34.7%** | `5.6e-17` |
| `Uniform-MaxK-Padded-Verify` | 3,053.0 | 74.11 | 24.27 ms | 61.4% | `5.6e-17` |
| `NoSpec-Autoregressive-Batch` | 1,679.7 | 24.00 | 14.29 ms | 0.0% | `5.6e-17` |
| `Serialized-PerClass-Verify` | 1,421.5 | 67.88 | 47.75 ms | 34.7% | `5.6e-17` |

## Reproduction

```bash
python3 multi-draft-parallel-verify-batch/verify.py
pytest -q multi-draft-parallel-verify-batch/tests/
/usr/bin/lean multi-draft-parallel-verify-batch/proofs.lean
```
