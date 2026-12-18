# Wafer-Scale & SRAM-First vs. HBM3e GPU Dataflow Simulator (`wafer-sram-dataflow-sim/`)

Physics-grounded architectural, memory-hierarchy, and TCO/throughput simulator comparing **SRAM-first accelerators** (**Groq LPU**, **Cerebras WSE-3 Pinned** & **WSE-3 MemoryX Streaming**) against **HBM3e GPUs** (**NVIDIA H100 SXM5**, **NVIDIA B200 SXM**) across **Llama-3-8B / 70B / 405B**, batch sizes $B \in \{1, 4, 16, 64, 256\}$, and context lengths $L \in \{1\text{K}, 8\text{K}, 32\text{K}, 128\text{K}\}$.

## Quickstart & Verification

```bash
# Run deterministic verification suite + claim.json contract check + pytest
python3 wafer-sram-dataflow-sim/verify.py && pytest -q wafer-sram-dataflow-sim/tests/

# Print full diagnostic sweep, crossover tables, and stress-test reports
python3 wafer-sram-dataflow-sim/analysis.py
```

## Module Layout

- `models.py`: Exact Llama-3-8B / 70B / 405B GQA + SwiGLU parameter counts, per-token KV cache footprints, decode FLOPs, and operational intensity $I(B, L)$.
- `hardware.py`: Calibrated hardware profiles (`H100_SXM5`, `B200_SXM`, `GROQ_LPU`, `WSE3_PINNED`, `WSE3_MEMORYX_STREAM`), roofline ridge points $I^*$, compute-to-memory ratios (TFLOP/s per GB), CapEx-per-GB, and 3-year amortized hourly TCO (CapEx + colo + PUE 1.3 electricity).
- `simulator.py`: Decode step latency (`t_compute`, `t_memory`, `t_stream`, `t_comm`, `t_kv_spill`), exact closed-form SRAM capacity wall $B_{\max}(L)$ and $L_{\max}(B)$, cluster throughput (`tok/s/kW`, `tok/s/40kW-rack`), and `$/1M tokens`.
- `analysis.py`: Full 300-point Cartesian sweep, exact integer crossover solvers $B^*(L)$ and $L^*(B)$ (unconstrained and TPOT-SLO-constrained), Pareto frontier extraction, CapEx sensitivity, and 3 `[NOT PROMISING]` stress tests.
- `verify.py` & `tests/test_simulator.py`: Deterministic verification contract and unit/regression test suite (<1s).
- `claim.json`: Machine-readable verified metrics contract checked automatically by `verify.py`.

## Key Verified Findings (Llama-3-70B FP8)

| Architecture | Ridge $I^*$ (FP8) | CapEx / GB | $B=1, L=1\text{K}$ TPOT (tok/s/u) | $B=64, L=1\text{K}$ (\$/1M tok, tok/s/kW) | $B=64, L=32\text{K}$ Chips & \$/1M tok |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **H100 SXM5** | `590.75` | `\$400` | `13.68 ms` (`73.1`) [2 GPUs] | `\$0.363`, `1,561` | `8 GPUs`, `\$1.936` |
| **B200 SXM** | `562.50` | `\$234` | `11.05 ms` (`90.5`) [1 GPU] | `\$0.201`, `3,004` | `4 GPUs`, `\$1.091` |
| **Groq LPU** | `9.38` | `\$86,957` | `2.00 ms` (`500.7`) [385 chips] | `\$9.251`, `129` | `2,251 chips`, `\$94.048` |
| **Cerebras WSE-3 Pinned** | `1.49` | `\$45,455` | `0.40 ms` (`2,486.2`) [3 wafers] | `\$1.129`, `1,446` | `12 wafers`, `\$3.992` |
| **Cerebras WSE-3 MemoryX** | `1.49` | `\$45,455` | `59.27 ms` (`16.9`) [1 wafer] | `\$39.282`, `42` | `10 wafers`, `\$42.658` |

- **Exact Crossovers**: Without a strict sub-2.5 ms TPOT SLO, **B200 SXM beats SRAM-first chips in `$/1M tokens` at $B^*=1$** across 8B/70B/405B due to a `194x–371x` CapEx-per-GB advantage. Against **H100 SXM5** in energy efficiency (`tok/s/kW`), **WSE-3 Pinned** leads at low batch until exact crossovers **$B^*(1\text{K}) = 34$** (70B), **$B^*(1\text{K}) = 17$** and **$B^*(32\text{K}) = 7$** (405B), and **$L^*(B=8) = 8{,}192$** (405B).
- **Three Verified Dead Ends**: (1) SRAM-only Groq pods hit a hard KV capacity wall (`B_max(32K)=6`, `B_max(128K)=1` on 576 chips; `2,251` chips at `B=64, L=32K`, `86.2x` costlier than B200); (2) HBM3e GPUs at `B=1` cannot break `2.59 ms` TPOT on 70B FP8 even at TP8 (`4.75 ms` on H100 TP8), though B200 FP4 TP4 reaches `2.21 ms` (`452.6 tok/s/u`); (3) Naive off-wafer MemoryX weight streaming at `B=1` slows WSE-3 by `147.4x` (`59.27 ms` @ 1.2 TB/s) to `2,741.9x` (`1,102.9 ms` @ 64 GB/s PCIe Gen5).
