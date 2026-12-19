# Sub-10ms Causal Streaming RVQ Neural Audio Codec (`neural-audio-codec-rvq-stream/`)

Wave 30 research lab investigating **sub-10ms strictly causal streaming Residual Vector Quantization (RVQ)** with **delayed-pattern parallel codebook decoding** and **exact Bitrate-Distortion-Latency (R-D-L) Pareto allocation** for full-duplex real-time speech agents.

## Problem Statement
Real-time full-duplex voice agents require end-to-end neural audio codec latency strictly below `10.0 ms` at `24 kHz`. Symmetric non-causal codecs breach the `10 ms` wall via future lookahead (`21.0 ms`), flattened autoregressive decoding across `Q = 8` codebooks exceeds the frame budget (`RTF = 3.0 > 1.0`), and unconditioned zero-delay parallel decoding collapses SNR due to RVQ residual mismatch.

## Pathways Tested
| Pathway | Verdict | Latency (ms) | Sub-10ms? | Bitrate (kbps) | SNR (dB) | Serial Steps / RTF |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`CausalRVQ-DelayedParallel`** | `[PROMISING]` | **`9.0 ms`** | Yes | `20.00 kbps` | **`55.11 dB`** | `1` / `RTF=0.25` |
| **`ParetoBitrate-RVQ-Allocator`** | `[PROMISING]` | **`9.0 ms`** | Yes | **`13.25 kbps` (-33.75%)** | **`32.14 dB`** | `1` / `RTF=0.25` |
| **`NonCausal-Lookahead-Codec`** (`4` frames) | `[NOT PROMISING]` | `21.0 ms` | No (`2.1x` over) | `20.00 kbps` | `8.95 dB` (trunc) | `1` / `RTF=0.25` |
| **`Flattened-AR-Sequential-RVQ`** (`Q=8` serial) | `[NOT PROMISING]` | `16.0 ms` | No (`800ms` backlog) | `20.00 kbps` | — | `8` / `RTF=3.00` |
| **`ZeroDelay-Independent-Parallel-RVQ`** (`d=0`) | `[NOT PROMISING]` | `5.0 ms` | Yes | `20.00 kbps` | `7.31 dB` (`-47.8dB`) | `1` / `RTF=0.25` |

- **Exact Causal Streaming Equivalence:** `stream_offline_max_abs_err = 0.0`, `0` codebook index mismatches, `rvq_telescoping_max_err = 1.110e-16`, `0` monotonic distortion violations.
- **Machine-Checked Lean 4.36.0 Core Proofs (`proofs.lean`):** 10 core theorems verified with `0` `sorry` and `0` custom axioms (`Init` only).

## Exact Reproduction Commands
```bash
/usr/bin/lean neural-audio-codec-rvq-stream/proofs.lean
python3 neural-audio-codec-rvq-stream/verify.py
pytest -q neural-audio-codec-rvq-stream/
```
