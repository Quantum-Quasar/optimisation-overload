# `differential-transformer-fused-attn`

Fused two-stream Differential Transformer attention eliminating double $V$-tile HBM reads, intermediate $O_1/O_2$ round-trips, and common-mode attention noise.

## Pathways Evaluated
1. **Novel Algorithm 1 — `Fused-SinglePass-DiffFlash`**: Single-kernel online-softmax Differential FlashAttention loading each $V$ tile once into SRAM, maintaining dual $(m_1, \ell_1, O_1)$ / $(m_2, \ell_2, O_2)$ states, and fusing subtraction + RMSNorm in the epilogue (`< 1e-12` FP64 parity).
2. **Novel Algorithm 2 — `Fused-SplitK-DiffDecode-SharedV`**: Persistent Split-K parallel decode sharing each $V$ load across both streams with exact dual log-sum-exp reduction (`>= 1.75x` faster than D1, `< 1e-12` FP64 parity).
3. **Dead End D1 — `Naive-TwoCall-FlashAttn`**: Launches 3 kernels (`FA1`, `FA2`, `Sub+RMSNorm`), reads $V$ twice, and writes/reads $O_1, O_2$ in HBM (`>= 1.75x` slower).
4. **Dead End D2 — `SingleAccum-SharedDenom-Approx`**: Shares one softmax normalizer across both streams, failing exactness (`> 0.05` L-inf error).
5. **Dead End D3 — `Standard-SingleStream-Softmax`**: Fails to cancel common-mode distractor attention noise (`>= 5x` worse distractor mass).

## Reproduction
```bash
python3 differential-transformer-fused-attn/verify.py
pytest -q differential-transformer-fused-attn/
/usr/bin/lean differential-transformer-fused-attn/proofs.lean
```
