# Kahan/Neumaier Compensated BF16 Reduction for 128K-Hidden-Dim RMSNorm/LayerNorm

Eliminates BF16 accumulation stagnation and variance drift across $d = 64\text{K}$–$128\text{K}$ hidden-dimension models using exact IEEE-754 BFloat16 Neumaier-compensated pair reductions.

## Pathways Tested
- **Novel Algorithm 1 (`Neumaier-BF16-WarpReduce-RMSNorm`)**: 256-lane Neumaier BF16-pair `(s, c)` reduction + two-pass centered variance.
- **Novel Algorithm 2 (`Hierarchical-BlockNeumaier-Welford-BF16`)**: 2-level 512-lane hierarchical Neumaier BF16-pair reduction with $O(\log L)$ compensated pair-merge tree and guaranteed non-negative centered variance.
- **Dead End D1 (`Naive-BF16-Sequential-Sum`)**: Uncompensated BF16 accumulation hitting the 256-term stagnation cliff.
- **Dead End D2 (`Naive-OnePass-BF16-E2MinusEsq`)**: One-pass $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$ suffering catastrophic cancellation on shifted hidden states.
- **Dead End D3 (`Classic-Kahan-NoNeumaier-OutlierSpike`)**: Classic Kahan without Neumaier's $|s| \ge |x|$ swap failing on mid-stream outlier spikes.

## Reproduction
```bash
python3 kahan-compensated-bf16-layernorm/verify.py
pytest -q kahan-compensated-bf16-layernorm/
/usr/bin/lean kahan-compensated-bf16-layernorm/proofs.lean
```
