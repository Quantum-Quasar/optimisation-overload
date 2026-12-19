# FPGA LUT-Based Persistent Single-Batch LLM Decode Pipeline

Models a 400 MHz HBM2e FPGA (`32` pseudo-channels, `460 GB/s` peak HBM BW) executing single-batch ($B=1$) `4096×4096` 3-bit LLM linear decode via Distributed-Arithmetic ($g=4$) LUT bit-serial weight streaming and double-buffered zero-HBM-stall prefetching with persistent on-chip URAM activations.

## Pathways & Headline Results (`4096×4096`, `b=3`, `256` PEs)

| Pathway | Verdict | Layer Latency (µs) | HBM Stall Cycles | PE Utilization | DSP48 Used | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`LUT-BitSerial-DA-GEMV` + `PingPong-ZeroStall-PersistentDecode`** | `[PROMISING]` | **123.237** | **0** | **99.71%** | **0** | Bit-exact integer parity (`0` mismatches for `b=2,3,4`), `0 B` off-chip act traffic, `1.519×` vs DSP-Unbuf, `1.497×` vs Unaligned |
| `DSP-BitParallel-Unbuffered-Decode` | `[NOT PROMISING]` | 187.200 | 9,344 | 87.52% | 256 | Pays full HBM fetch + AXI latency per tile, wastes DSP48s on 3-bit weights |
| `Unaligned-SmallTile-HBM-Stream` (`Tk=64`) | `[NOT PROMISING]` | 184.440 | 24,552 | 66.62% | 0 | Breaks HBM row-buffer locality (`25%` BW eff), violates $C_{\text{fetch}} \le C_{\text{comp}}$ |

## Reproduction

```bash
/usr/bin/lean fpga-lut-ultra-low-latency-decode/proofs.lean
python3 fpga-lut-ultra-low-latency-decode/verify.py
pytest -q fpga-lut-ultra-low-latency-decode/tests/
```
