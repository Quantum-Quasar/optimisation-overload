# ALiBi/NoPE/RoPE Hybrid Length Extrapolation (`alibi-rope-hybrid-extrapolation`)

Length-extrapolation attention-entropy bounds for ALiBi/NoPE/RoPE hybrid architectures enabling zero-finetune $256\times$ generalization ($4\text{K} \to 1\text{M}$ tokens).

## Pathways Tested

- **Novel Algorithm 1 (`Entropy-Bounded-ALiBi-RoPE-NoPE-Hybrid`)**: 3:1 local ALiBi-damped RoPE layers + global NoPE layers with $\lambda(L) = \ln(L)/\ln(L_{\text{train}})$ log-entropy scaling; maintains `>= 99%` needle recall and `< 0.75` nat entropy drift up to $1\text{M}$ tokens.
- **Novel Algorithm 2 (`Adaptive-Head-Slope-Hybrid-Router`)**: Intra-layer multi-head geometric ALiBi slopes + sharper global log-scaled NoPE retrieval heads (`>= 99.5%` recall and `< 0.50` nat drift at $1\text{M}$ tokens).
- **Dead End D1 (`Pure-RoPE-ZeroFinetune-Extrap`)**: OOD rotary phase aliasing beyond $L_{\text{train}}$ collapses needle recall to `< 5%` at $1\text{M}$.
- **Dead End D2 (`Pure-ALiBi-1M-Needle`)**: Linear distance decay $-m \cdot d$ erases distant needles (`< 5%` recall at $1\text{M}$).
- **Dead End D3 (`Unscaled-Pure-NoPE-Dilution`)**: $\Theta(\ln L)$ background softmax dilution collapses needle recall to `< 35%` at $1\text{M}$.

## Reproduction

```bash
python3 alibi-rope-hybrid-extrapolation/verify.py
pytest -q alibi-rope-hybrid-extrapolation/
/usr/bin/lean alibi-rope-hybrid-extrapolation/proofs.lean
```
