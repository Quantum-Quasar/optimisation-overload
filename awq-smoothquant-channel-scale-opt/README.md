# Joint Activation-Weight Channel-Wise Smoothing ($\alpha^*$) Convex Optimization

Eliminates systematic outlier quantization cliffs in W4A4 INT4 and FP4-E2M1 linear layers by jointly optimizing per-channel smoothing scales $s_j$.

## Pathways Tested
- **Novel Algorithm 1 (`LogConvex-AlphaStar-Opt`)**: Closed-form AM-GM log-convex optimal per-channel scaling $s_j^*$ balancing activation and weight quantization variance bounds.
- **Novel Algorithm 2 (`AWQ-SmoothQuant-Joint-Coordinate-FP4`)**: Salience-weighted two-regime $(\alpha_{\text{out}}, \alpha_{\text{bulk}})$ grid + top-outlier coordinate refinement minimizing exact empirical INT4/FP4 output MSE.
- **Dead End D1 (`RTN-NoSmooth-INT4`)**: Unsmoothed round-to-nearest quantization.
- **Dead End D2 (`Uniform-Alpha05-SmoothQuant`)**: Fixed global $\alpha = 0.5$ SmoothQuant.
- **Dead End D3 (`Aggressive-Alpha10-ActivationOnly`)**: Global $\alpha = 1.0$ shifting all range onto weights.

## Reproduction
```bash
python3 awq-smoothquant-channel-scale-opt/verify.py
pytest -q awq-smoothquant-channel-scale-opt/
/usr/bin/lean awq-smoothquant-channel-scale-opt/proofs.lean
```
