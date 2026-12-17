# SSM & Hybrid State-Routing Lab (`ssm-hybrid-state-routing/`)

Algorithmic, information-theoretic, and decode-roofline study comparing **Exact Causal Softmax Attention**, **Mamba-2 / Scalar-Decay SSD**, **Gated DeltaNet** (online delta-rule associative memory), **Sliding-Window Attention (SWA)**, and **Hybrid SSM + Attention** architectures (**Jamba**, **Samba**, **Zamba Shared-KV**).

## Quick Verification (< 5s, Deterministic)

```bash
python3 ssm-hybrid-state-routing/verify.py
python3 -m pytest -q ssm-hybrid-state-routing/tests/test_ssm_hybrid.py
```

Run the full benchmark printout:
```bash
python3 ssm-hybrid-state-routing/benchmarks.py
```

## Directory Contents
- `models.py` — Exact FP64 implementations of Causal Softmax Attention (parallel + incremental KV-cache), SWA, Mamba-2 SSD (recurrent, semiseparable quadratic dual, and chunkwise dual), Gated DeltaNet (recurrent, exact chunkwise WY parallel form, and no-overwrite ablation), and Hybrid layer-routing presets.
- `roofline.py` — Exact per-sequence HBM state/KV footprint, H100 80GB (3.35 TB/s) decode bandwidth roofline across $L \in \{4\text{K}, 32\text{K}, 128\text{K}, 1\text{M}\}$, exact memory crossover $L^*_{\text{mem}} = \frac{n_h d_s}{2 n_{kv}}$, and state-capacity walls $M^*(d_h, d_s)$.
- `benchmarks.py` — Five reproducible stress tests: (1) MQAR capacity scaling + empirical SIR law, (2) AdamW-trained MQAR readout, (3) Exact Variable-Overwrite tracking (hot overwrites vs. cold idle retention), (4) Long-Range NIAH string copying ($L \in \{256..8192\}$) & 2-Hop Hybrid Layer Placement (`early`, `uniform`, `middle`, `final`), and (5) H100 80GB decode roofline.
- `PROOFS.md` — Formal proofs of SSD duality, Gated DeltaNet WY chunkwise equivalence, scalar-decay recency-vs-retention impossibility, state-capacity walls $M^*(d_h, d_s)$, and memory crossover $L^*_{\text{mem}}$.
- `verify.py` & `tests/test_ssm_hybrid.py` — Deterministic verification suite (`< 1e-12` algebraic parity + benchmark and roofline assertions).
- `claim.json` — Machine-readable verification contract.

## Key Verified Findings
1. **Exact Algebraic Dualities (`< 1e-12`):** Mamba-2 SSD (recurrent $\equiv$ quadratic $\equiv$ chunkwise) and Gated DeltaNet (recurrent $\equiv$ chunkwise WY parallel form via unit-lower-triangular $(I+A)^{-1}$) match to machine precision on arbitrary non-divisible sequence lengths and non-zero initial states.
2. **State-Capacity Wall $M^*(d_h, d_s)$ & Empirical SIR Law:** Pure additive SSD obeys $\operatorname{SIR} = d_s / (M - 1)$ (`4.45` vs. `4.57` at $M=8$; `1.02` vs. `1.03` at $M=32$; `0.25` vs. `0.25` at $M=128$). Even with a trained 2-layer MLP readout, pure fixed-state models collapse once $M > d_s$ (`0.741` SSD, `0.444` single-pass $\beta=1$ DeltaNet at $M=32, d_s=16$), whereas Exact Attention (`1.000`) and Hybrid (`0.988`–`1.000`) remain exact.
3. **Exact Variable-Overwrite Tracking (Gated DeltaNet vs. Scalar-Decay Impossibility):** On $V=16$ variables ($8$ hot overwritten $U=8\times$, $8$ cold idle for $60$ steps), Gated DeltaNet achieves **`1.000` overall (`1.000` hot, `1.000` cold)**, whereas scalar-decay SSD hits an inescapable dilemma: $\alpha=1.0$ collapses on hot overwrites (`0.200`), $\alpha=0.90$ wipes out cold variables (`0.000`), and removing the delta-rule overwrite term (`- beta_t S_{t-1} k_t k_t^T`) collapses hot tracking to `0.769`.
4. **Hybrid Placement & 1M-Context Roofline:** Uniformly interleaved global attention (`Jamba-12.5%` / `Zamba Shared-KV`) restores `1.000` 2-hop recall and `1.000` 64-token NIAH across $L=256..8192$ while cutting 1M-context HBM footprint from **`128.0 GiB` (OOM on H100 80GB)** to **`16.03 GiB` (`8.0×`, `4.73×` B1 speedup)** for Jamba-12.5% and **`4.02 GiB` (`31.8×`, `maxB=14`)** for Zamba Shared-KV. Clustering all attention layers at the final layers (`final=[6,7]`) or early layers (`early=[0,1]`) fails 2-hop state-routed recall (`0.500` / `0.512`).
