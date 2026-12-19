# `int8-kv-per-token-asymmetric`

**Wave 72 — INT8 Per-Token Asymmetric KV-Cache Quantization with Outlier Sink Preservation**

## Problem Statement
Long-context KV caches exhibit two interacting pathologies: (1) the first $S=4$ attention-sink tokens carry $15\times$–$22\times$ larger norms and disproportionate softmax mass, and (2) Keys ($K$) exhibit static per-channel outliers while Values ($V$) exhibit strong per-token asymmetric (non-zero-mean) shifts. Symmetric quantization without sink pinning wastes half the INT8 dynamic range and distorts sink attention logits.

## Pathways Tested
- **Novel Algorithm 1 (`INT8-AsymPerToken-SinkFP16`)**: Pins first $S=4$ sink tokens in exact FP16; quantizes remaining $K, V$ per-token asymmetrically (`uint8`, `8.28` eff. bits/elem).
- **Novel Algorithm 2 (`INT8-HybridKChannelVToken-SinkPin`)**: Pins first $S=4$ sink tokens in FP16; quantizes $K$ per-channel asymmetric (matching static channel outliers) and $V$ per-token asymmetric (matching dynamic per-token shifts), at `8.17` eff. bits/elem (`1.96x` compression vs FP16).
- **Dead End D1 (`INT8-Symmetric-PerTensor-NoSink`)**: Global symmetric INT8 across entire $K, V$ without sink protection.
- **Dead End D2 (`INT8-Symmetric-PerToken-NoSink`)**: Per-token symmetric INT8 without zero-point or sink preservation.
- **Dead End D3 (`INT4-Symmetric-PerToken-NoSink`)**: Aggressive unprotected INT4 per-token symmetric quantization.

## Headline Quantitative Results
| Workload ($L=1024, d=128$) | `A1: AsymPerToken-Sink` | `A2: HybridKChanVTok-Sink` (`8.17 b`) | `D1: SymPerTensor` | `D2: SymPerToken` | `D3: INT4-NoSink` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `longctx_needle_1k_sinks` | `84.60 dB` | **`90.65 dB`** (`KL=2.7e-6`) | `27.98 dB` | `28.51 dB` | `13.33 dB` |
| `heavy_asym_post_silu_head` | `79.16 dB` | **`87.11 dB`** (`KL=5.4e-6`) | `20.00 dB` | `21.26 dB` | `7.18 dB` |
| `extreme_sink_outlier_head` | `80.77 dB` | **`87.43 dB`** (`KL=4.3e-6`) | `27.78 dB` | `32.42 dB` | `5.66 dB` |

- Both `A1` and `A2` achieve `0.0` sink MSE and `100%` needle top-1 retrieval accuracy at `~1.96x` compression vs FP16.
- `A2` beats `A1` by `+6.05` to `+7.95 dB`, `D1` by `+59.65` to `+67.11 dB`, `D2` by `+55.01` to `+65.85 dB`, and `D3` by `+77.32` to `+81.77 dB`.
- **Lean 4.36.0 (`proofs.lean`)**: `10` theorems verified (`Init` only, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean int8-kv-per-token-asymmetric/proofs.lean
python3 int8-kv-per-token-asymmetric/verify.py
pytest -q int8-kv-per-token-asymmetric/
```
