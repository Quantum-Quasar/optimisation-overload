# End-to-End Hardware-to-API $/1M-Token Roofline TCO Model

Couples TensorCore MFU, HBM decode bandwidth, KV-cache concurrency capacity, weight/KV quantization (BF16/FP8/FP4), facility power PUE, and 3-year CapEx depreciation into an exact \$/1M-token API TCO optimizer.

## Pathways Tested
- **Novel Algorithm 1 (`Coupled-Roofline-TCO-Optimizer`)**: Jointly optimizes `(W_fmt, KV_fmt, B*)` under TPOT SLO and HBM capacity constraints on colocated nodes.
- **Novel Algorithm 2 (`Disaggregated-PD-Quant-TCO-Planner`)**: Solves the exact Prefill:Decode pool ratio $r_{P:D}$ with quantized weights & KV cache to eliminate prefill-decode interference.
- **Dead End D1 (`PeakFLOPS-Naive-Pricing`)**: Prices tokens from 100% MFU datasheet peak FLOPS, catastrophically underestimating true TCO by `>= 2.5x`.
- **Dead End D2 (`Unquantized-BF16-Colocated-FixedBatch`)**: Serves BF16 weights + BF16 KV cache at fixed batch `B=16`, inflating TCO by `>= 3.0x`.
- **Dead End D3 (`ZeroOpEx-CapExOnly-Model`)**: Ignores PUE-amplified power + colocation OpEx, understating hourly TCO by `>= 12%`.

## Reproduction
```bash
python3 llm-cost-per-token-roofline-tco/verify.py
pytest -q llm-cost-per-token-roofline-tco/
/usr/bin/lean llm-cost-per-token-roofline-tco/proofs.lean
```
