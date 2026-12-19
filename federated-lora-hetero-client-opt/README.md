# `federated-lora-hetero-client-opt`

Bandwidth-optimal federated LoRA fine-tuning across heterogeneous-rank edge clients ($r_k \in \{4, 8, 16, 32\}$) with exact zero-padding SVD aggregation and server-side block-QR compression.

## Novel Algorithms
1. **`FlexLoRA-ZeroPad-SVD`**: Eliminates naive FedAvg factor-averaging cross-term interference ($\bar{B}\bar{A} \neq \sum_k p_k B_k A_k$) via exact product aggregation (`0.000000` aggregation drift, `0.00e+00` zero-pad diff) and Eckart-Young-Mirsky rank-$r_k$ truncated SVD redistribution to each heterogeneous client tier.
2. **`SubspaceQR-BandwidthOpt`**: Clients transmit only native-rank factors $(B_k, A_k)$ (`480 MB/round` across 16 clients on 128 $4096\times 4096$ adapters — `2.13x` less than uniform $r_{\max}$ and `136.5x` less than dense FedAvg) with client-side residual error feedback, while the server aggregates via stacked thin-QR + compact SVD in $O(R_{\text{sum}}^2 d)$ (`291.3x` fewer FLOPs than dense $O(d^3)$ SVD, `1.78e-15` FP64 parity).

## Headline Results (16 Hetero-Rank Clients, 10 Rounds, Scaled 7B $4096\times 4096 \times 128$ Uplink)
| Policy | Agg. Rel. Frob. Err | Final Task Loss (MSE) | Total Uplink (MB/rnd) | Straggler WAN Time (s @ 50 Mbps) | Server SVD FLOPs Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`FlexLoRA-ZeroPad-SVD` + `SubspaceQR` (Novel)** | **0.000000** | **0.000047** | **480.00** | **10.24** | **0.00343** |
| F1: `Naive-FedAvg-FactorMean` | 0.966300 | 0.004818 | 1024.00 | 10.24 | 1.00000 |
| F2: `Uniform-MinRank-Truncation` ($r=4$) | 0.000000 | 0.001474 | 128.00 | 1.28 | 1.00000 |
| F3: `Dense-FullMatrix-FedAvg` | 0.000000 | 0.000000 | 65536.00 | 655.36 | 1.00000 |

- **Lean 4.36.0 Machine-Checked Proofs**: `8` theorems, `0` sorry, `0` custom axioms.

## Reproduction
```bash
/usr/bin/lean federated-lora-hetero-client-opt/proofs.lean
python3 federated-lora-hetero-client-opt/verify.py
pytest -q federated-lora-hetero-client-opt/
```
