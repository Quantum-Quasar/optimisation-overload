# `diloco-demo-comms/` — Low-Communication & Geo-Distributed Training

Empirical and analytical study of low-communication distributed training (**Sync DDP**, **DiLoCo**, **DeMo**, **PowerSGD**, and **Hybrid / Novel compositions**) for `docs/AI Compute Optimization Audit.md` **Section 4.6.3**.

## Quick Reproduction

```bash
# Fast deterministic verification & parity test suite (~0.2s)
python3 diloco-demo-comms/verify.py

# Full 32-run empirical + analytical benchmark suite (regenerates results.json)
python3 diloco-demo-comms/run_benchmarks.py
```

## Architecture & Files
- `model.py` — Pure-NumPy Causal Transformer LM (`23,456` params: 2 layers, `d=32`, `H=4`, `d_ff=96`, `V=32`, `T=24`, RMSNorm, GELU) with exact analytic backpropagation (verified to `1.71e-8` max relative error against central finite differences) and a deterministic `StructuredSequenceDataset` (Markov transitions + in-context associative recall).
- `algorithms.py` — Clean, deterministic implementations of:
  1. **SyncDDP** (`run_sync_ddp`): Exact BF16 ring AllReduce every step across $M \in \{2, 4, 8\}$ workers.
  2. **DiLoCo** (`run_diloco`): Inner AdamW for $H \in \{50, 200, 500, 1000\}$ steps + outer Nesterov momentum ($\eta=0.7, \mu=0.9$) across $M \in \{2, 4, 8\}$ islands, plus FedAvg ($\mu=0$), outer compression (`int8`, `int4_ef`, `topk_ef`, `dct_topk_ef`), and 1-round stale streaming.
  3. **DeMo** (`run_demo`): Decoupled local momentum + chunked 1D/2D orthonormal DCT-II top-$k$ extraction + built-in error feedback ($m_t \leftarrow m_t - q_t$) + sparse AllGather + sign-SGD update.
  4. **PowerSGD** (`run_powersgd`): Warm-started rank-$r$ ($r \in \{1, 2, 4\}$) power iteration with thin QR orthogonalization, error feedback, and 1D/embedding bypass toggle.
  5. **Hierarchical DeMo + DiLoCo** (`run_hierarchical_demo_diloco`): Intra-island DeMo (2 workers/island) composed with inter-island WAN DiLoCo-INT8 (2 islands, $H=200$).
- `analytical_model.py` — Exact closed-form break-even bandwidth $B^*(N, H, M, c, F_{\text{island}}, D_{\text{step}}, \alpha, \epsilon)$ and Monte Carlo straggler/jitter wall-clock simulator across **10 Gbps WAN**, **100 Gbps RoCEv2**, and **400 Gbps InfiniBand NDR**.
- `run_benchmarks.py` / `results.json` — Complete 32-run benchmark suite (`T=2000`, matched `global_batch=16` = `768,000` tokens across all runs).
- `tests/test_diloco_demo.py` / `verify.py` / `claim.json` — Deterministic verification suite and machine-readable verification contract.

## Exact Break-Even Bandwidth Threshold $B^*$

For ring AllReduce of $N$ parameters at $b$ bytes/param across $M$ islands with compression factor $c \ge 1$ every $H$ steps, one-way link latency $\alpha$, sustained island compute $F_{\text{island}}$ (FLOP/s), and per-step compute $\text{FLOPs}_{\text{step}} = 6 N D_{\text{local}}$:

$$t_{\text{comm/sync}} = 2(M - 1)\alpha + \frac{2(M - 1)}{M} \cdot \frac{N b}{c \cdot B}, \qquad t_{\text{comp}} = \frac{6 N D_{\text{local}}}{F_{\text{island}}}$$

Setting amortized communication $\frac{t_{\text{comm/sync}}}{H} = \epsilon \cdot t_{\text{comp}}$ yields the exact break-even bandwidth:

$$B^* = \frac{2(M - 1)}{M} \cdot \frac{N b}{c \left(\epsilon H \cdot \frac{6 N D_{\text{local}}}{F_{\text{island}}} - 2(M - 1)\alpha\right)} \quad \text{(bytes/s)}$$

Two structural laws follow immediately:
1. **Latency Wall ($B^* = \infty$):** Whenever $2(M-1)\alpha \ge \epsilon H t_{\text{comp}}$, **no finite bandwidth** can hold per-step ($H=1$) communication below $\epsilon$. On a 40 ms WAN ($\alpha=40\text{ ms}$, $M=4$), $2(M-1)\alpha = 240\text{ ms}$ exceeds $10\%$ of a 7B LLM's $773\text{ ms}$ step compute—meaning **SyncDDP, PowerSGD, and DeMo all hit $B^*_{\text{WAN}} = \infty$** unless cadence $H > 1$ amortizes RTT.
2. **Scale Invariance in $N$ (Zero-Latency Limit):** When $\alpha \to 0$, $N$ cancels out completely: $B^*_{\text{ideal}} = \frac{2(M-1)}{M} \cdot \frac{b F_{\text{island}}}{6 c H D_{\text{local}} \epsilon}$, showing that break-even bandwidth scales with **compute-to-batch ratio** $F_{\text{island}}/D_{\text{local}}$ rather than parameter count $N$.

## Key Empirical & Simulated Results (`T=2000`, `M=4`)

| Method | Final Val Loss | $\Delta$ vs. DDP | Comm (MB) | Reduction | 10G WAN Speedup (7B) | 100G RoCE Speedup | 400G IB Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SyncDDP-M4 (BF16)** | `2.7662` | `+0.0000` | `140.74` | `1.0×` | `1.00×` (95.4% comm) | `1.00×` (59.9% comm) | `1.00×` (0.0% comm) |
| **DeMo (s=8, k=1, EF)** | **`2.6765`** | **`-0.0896`** | `6.91` | **`20.4×`** | `14.78×` (32× LLM) | `2.40×` | `0.96×` *(inversion)* |
| **Hier DeMo + DiLoCo-INT8 (2×2, H=200)** | **`2.7713`** | **`+0.0051`** | `4.85` | **`29.0×`** (~580× WAN) | — | — | — |
| **PowerSGD (r=2, bypass+EF)** | `2.7925` | `+0.0263` | `30.14` | `4.7×` (~16× LLM) | `10.14×` | `2.37×` | `0.95×` *(inversion)* |
| **DiLoCo (H=50, BF16)** | `2.8598` | `+0.0937` | `2.82` | `50.0×` | `15.48×` | `2.42×` | `1.00×` |
| **DiLoCo (H=200, BF16)** | `2.8826` | `+0.1165` | `0.70` | `200.0×` | `20.13×` | `2.51×` | `1.00×` |
| **DiLoCo-INT8 (H=200)** | **`2.8826`** | `+0.1164` | `0.36` | **`387.8×`** | **`21.12×`** | `2.52×` | `1.01×` |
| **DiLoCo-INT4-EF (H=200)** | **`2.8822`** | `+0.1160` | `0.20` | **`711.1×`** | — | — | — |
| *DeMo-noEF (k=2) [FAIL]* | `3.0603` | `+0.2942` | `13.82` | `10.2×` | — | — | — |
| *PowerSGD r=1 noBypass+noEF [FAIL]* | `3.0572` | `+0.2910` | `7.61` | `18.5×` | — | — | — |
| *DiLoCo-TopK10-EF (H=200) [FAIL]* | `3.0100` | `+0.2438` | `0.14` | `1002.4×` | — | — | — |
| *Streaming-DiLoCo stale-1 (H=200) [FAIL]* | `3.3033` | `+0.5371` | `0.70` | `200.0×` | `22.34×` *(diverged)* | — | — |
