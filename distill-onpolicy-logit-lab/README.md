# `distill-onpolicy-logit-lab`

Algorithmic and training-systems research benchmark comparing **On-Policy Distillation (GKD)**, **Forward/Reverse KL & Generalized JSD**, **Top-$K$ Sparse Logit Distillation with Exact Tail-Mass Bucket**, and the **Online Teacher vs. Offline Logit-Caching Storage/Bandwidth/FLOPs Roofline** (Audit Section 4.7).

## Quick Reproduction

```bash
python3 run_benchmarks.py
python3 verify.py && python3 -m pytest -q
```

All tests and verification checks run deterministically in `< 5s` on CPU (NumPy FP64).

## Modules

- `divergences.py`: Exact analytical losses and gradients (Forward KL, Reverse KL, Entropy-Regularized Reverse KL, Generalized JSD($\beta$), Skew-Forward/Reverse KL, Naive Top-$K$, Top-$K$ + Tail-Mass Bucket) + multi-modal capacity-constrained benchmark ($V=64, M=4$ modes).
- `autoregressive_gkd.py`: Multi-step autoregressive sequence distillation ($T=8, V=36$, prompt-conditioned valid/forbidden modes + off-manifold recovery) with a capacity-constrained recurrent student (`hidden_dim=6`, exact analytical BPTT) measuring rollout KL/JSD, compounding exposure-bias drift, off-manifold error rate, mode recall, and entropy.
- `sparse_logits.py`: Large-vocabulary ($V=128{,}256$) Zipfian logit truncation benchmark across $K \in \{8, 32, 64, 128\}$ and low/medium/high entropy regimes, verifying the **Exact Top-$K$ Tail-Mass Bucket Gradient Identity** (`0.0` top-$K$ bias, `6.1x–24.5x` lower L2 gradient error) and heavy-tail calibration training bias ($V=2048, K=32$).
- `roofline_model.py`: Exact storage, NVMe/PFS read bandwidth, GPU-hours, dollar cost, and closed-form break-even epoch $E^*$ roofline model on H100-SXM5 BF16 (1T tokens, `70B->8B` and `405B->8B`, $E \in \{1, 2, 4, 8\}$).
- `verify.py` & `tests/test_distill_lab.py`: Deterministic finite-difference gradient checks (`< 1e-8`), zero-bias identity assertions (`< 1e-14`), and `claim.json` parity contract.

## Key Verified Findings

| Domain | Key Quantitative Result |
| :--- | :--- |
| **Multi-Modal Capacity ($V=64, M=4$)** | Forward KL hallucinates **56.17%** invalid bridge mass (`Prec=43.83%`); Pure Reverse KL cuts bridge mass to **0.50%** (`Prec=99.50%`) but collapses mode recall to **25.0%** (`1/4`) and entropy to **0.527x**. |
| **Autoregressive Rollouts ($T=8, V=36$)** | Mixed On-Policy GKD-JSD ($\lambda=0.5$) achieves lowest rollout JSD (**0.182** vs. 0.217 off-policy JSD / 0.293 FKL), cuts exposure-bias drift **3.01x** (`+2.298 -> +0.764`), and cuts off-manifold tokens **8.0x** vs. FKL (`7.08% -> 0.89%`) while preserving `79.2%` mode recall. |
| **Top-$K$ Tail-Mass Bucket ($V=128\text{K}$)** | **Exact zero gradient bias (`0.00e+00`)** on all top-$K$ logits and exact tail-sum conservation; **6.09x–24.49x** lower full-vocab gradient L2 error and **36.5x** lower calibrated FKL (`0.0589` vs. `2.1492`) than naive top-$K$ truncation, at **333x–5,130x** storage compression. |
| **Systems Roofline (1T tok, H100 BF16)** | Full $V=128\text{K}$ FP16 caching hits a **256 PB** / **2.637 GB/s/GPU** I/O wall ($E^* = \infty$ for `70B->8B`, $15.11$ for `405B->8B`). Offline Top-$K=64$ + Tail-Bucket uses **386 TB** (`0.004 GB/s/GPU`), breaks even at $E^* = 1.086$ (`70B->8B`) / $1.015$ (`405B->8B`), and saves **33.2%–62.8%** (`70B->8B`) and **46.2%–82.0%** (`405B->8B`) across $E \in \{2,4,8\}$. At $E=1$, online teacher wins. |
