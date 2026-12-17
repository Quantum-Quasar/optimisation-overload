# Optimal Selective Activation Recomputation DP vs. CPU Offload Under HBM Caps

Exact algorithmic and systems study of activation memory optimization for long-context LLM training (`Llama-7B` and `Llama-70B`, $L \in \{4\text{K}, 16\text{K}, 64\text{K}, 128\text{K}\}$) under strict HBM budgets on **80GB H100 (PCIe Gen5 64 GB/s)** and **192GB B200 / Grace-Hopper (NVLink-C2C 450 GB/s)**.

## Components
- `hardware.py`: Roofline GPU compute/HBM and host-device DMA specifications (`H100-80GB-PCIe5`, `B200-192GB-NVLink-C2C`).
- `model_graph.py`: Exact per-operator Transformer layer computation graph (`attn_rmsnorm`, `qkv_proj`, `flash_attn` $O(L)$ vs. `eager_qk_softmax`/`eager_pv` $O(L^2)$, `o_proj`, `attn_dropout_resid`, `mlp_rmsnorm`, `mlp_gate_up`, `mlp_swiglu_act`, `mlp_down_proj`, `mlp_dropout_resid`) with exact activation bytes, FLOPs, and HBM I/O.
- `dp_solver.py`:
  - Baselines: No Checkpointing, Megatron Full Layer-Level Checkpointing, Uniform 2-Level $\sqrt{N}$ Checkpointing (Chen et al.).
  - Exact Intra-Layer Treewidth-1 Chain DP + $2^K$ brute-force oracle.
  - Exact NumPy-vectorized Pareto-pruned Multi-Layer Selective Checkpointing DP (with optimal super-segment fallback) + $(2^K)^N$ brute-force oracle.
- `offload_sim.py`: Discrete-event 3-stream (`Compute`, `D2H`, `H2D`) simulator for synchronous blocking CPU offload and asynchronous overlapped CPU offload with bounded 1-layer staging buffers, plus closed-form zero-stall DMA offload ceiling.
- `hybrid_pareto.py`: 3-way per-operator (`KEEP` / `RECOMPUTE` / `OFFLOAD`) Hybrid Selective-Recompute + Async-Offload Pareto solver and benchmark sweep runner.
- `verify.py`: Fast (`<8s`), deterministic 25-test pytest suite proving exact DP optimality and verifying all `[PROMISING]` and `[NOT PROMISING]` regimes.

## Quickstart & Verification
```bash
# Run deterministic verification suite (25 tests, ~7.3s)
python3 -m pytest -q verify.py

# Run full HBM cap & hardware Pareto sweep
python3 hybrid_pareto.py
```

## Key Verified Results
| Scenario (No-Ckpt $\to$ HBM Cap) | Full Layer Ckpt | Exact Selective DP (HBM-only) | Sync PCIe5/C2C Offload | Naive Async Full Offload | Hybrid Selective DP + Async Offload |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **7B, $L=16\text{K}$, H100** (`68.4 GiB` $\to$ `58.2 GiB`, 15% over) | `+32.5%` time (`+32.0%` FLOPs) | **`+0.82%` time (`+0.0037%` FLOPs)** | `2.54x` (`+154%`) | `1.57x` (`+57%`) | **`0.00%`** |
| **7B, $L=16\text{K}$, H100** (`68.4 GiB` $\to$ `20.0 GiB`, tight) | `+32.5%` time | **`+16.0%` time** | `2.54x` (`+154%`) | `1.57x` (`+57%`) | **`+4.3%`** (`0.0%` stall) |
| **7B, $L=128\text{K}$, H100** (`547.5 GiB` $\to$ `60.0 GiB`) | `+30.0%` time | **`+17.8%` time** (`+7.3%` FLOPs @ `85 GiB`) | `1.53x` | **OOM** (staging buf) | **`+0.3%`** (`0.0%` stall) |
| **70B TP=8, $L=128\text{K}$, B200 C2C** (`355.6 GiB` $\to$ `140 GiB`) | `+30.7%` time | **`+6.1%` time** | `1.14x` | `1.00x` (`0.0%`) | **`0.00%`** |
