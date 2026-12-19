# `nf4-double-quant-block-opt`

**Wave 72 — NormalFloat4 Double-Quantization Block-Size & Second-Order Scale Bit-Allocation**

## Problem Statement
4-bit NormalFloat4 (NF4) achieves information-theoretically optimal quantile quantization for zero-mean Gaussian weights, but real LLM weight matrices exhibit $15\times$–$30\times$ cross-channel variance spread and localized heavy-tailed outlier spikes. Single-quantization FP32 block scales ($B_1=64$) inflate storage to `4.50 bpw`, whereas naive coarse blocks ($B_1=512$) or aggressive 4-bit linear double-quantization collapse reconstruction SQNR.

## Pathways Tested
- **Novel Algorithm 1 (`NF4-DoubleQuant-LogScale-B64`)**: NF4 ($B_1=64$) with unsigned log-domain 8-bit double quantization ($B_2=256$, FP32 min/max meta-scales), eliminating sign-bit waste and preserving uniform relative scale precision across multi-decade variance spreads (`4.1289 bpw`).
- **Novel Algorithm 2 (`NF4-AdaptiveBlock-ParetoDQ`)**: Crest-factor-guided adaptive block allocator routing the top 25% heavy-tailed chunks to fine $B_1=32$ blocks (6-bit log-scales) and 75% Gaussian chunks to coarse $B_1=128$ blocks (8-bit log-scales) with 1-bit chunk routing (`4.1050 bpw`).
- **Dead End D1 (`INT4-Uniform-SingleQuant-B64`)**: Uniform INT4 with FP32 scales (`4.5000 bpw`).
- **Dead End D2 (`NF4-CoarseBlock-B512-NoDQ`)**: Coarse $B_1=512$ NF4 without double quantization (`4.0625 bpw`).
- **Dead End D3 (`NF4-Naive4BitLinearScaleDQ`)**: Naive 4-bit linear double quantization of first-order scales (`4.0645 bpw`).

## Headline Quantitative Results
| Workload | `A1: LogScale-B64` (4.1289 bpw) | `A2: Adaptive-ParetoDQ` (4.1050 bpw) | `D1: INT4-Single` (4.50 bpw) | `D2: NF4-B512` (4.0625 bpw) | `D3: 4b-LinDQ` (4.0645 bpw) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama3_mlp_up_proj` | `18.32 dB` | **`19.66 dB`** | `15.02 dB` | `13.14 dB` | `10.28 dB` |
| `qwen_attn_o_proj` | `18.56 dB` | **`19.65 dB`** | `15.28 dB` | `13.26 dB` | `10.84 dB` |
| `deepseek_moe_expert_down` | `18.94 dB` | **`19.84 dB`** | `15.81 dB` | `13.20 dB` | `10.89 dB` |

- `NF4-AdaptiveBlock-ParetoDQ` beats fixed `LogScale-B64` by `+0.90` to `+1.34 dB` SQNR at **lower** average bit-width (`4.1050` vs `4.1289 bpw`).
- Beats `D1` by `+4.03` to `+4.64 dB` (while saving `0.395 bpw`), `D2` by `+6.39` to `+6.64 dB`, and `D3` by `+8.80` to `+9.38 dB`.
- **Lean 4.36.0 (`proofs.lean`)**: `10` theorems verified (`Init` only, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean nf4-double-quant-block-opt/proofs.lean
python3 nf4-double-quant-block-opt/verify.py
pytest -q nf4-double-quant-block-opt/
```
