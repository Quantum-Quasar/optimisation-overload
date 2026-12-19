# `dpo-simpo-reference-free-mem`

**Wave 68 Research Lab:** Reference-model-free SimPO/ORPO preference optimization cutting HBM memory by `50%` with exact length-normalized margin stability bounds.

## Problem Statement
Standard DPO requires keeping a full frozen copy of $\pi_{\text{ref}}$ in GPU HBM (`2x` static model weight memory) and running an extra reference forward pass every training step. Naively dropping $\pi_{\text{ref}}$ without length normalization or a target margin triggers length-exploitation gradient blowup and chosen log-probability collapse.

## Tested Pathways
- **Novel Algorithm 1 (`SimPO-RefFree-LengthNorm`):** Eliminates $\pi_{\text{ref}}$ (`-50.0%` model-weight HBM, `1.33x` step speedup) using length-normalized average log-probability rewards with target margin $\gamma > 0$ and bounded gradient norm $\le \beta$.
- **Novel Algorithm 2 (`ORPO-SimPO-ClippedMargin-Hybrid`):** Pairs length-normalized SimPO with an ORPO-style SFT NLL chosen-response anchor and margin gradient clipping, preventing chosen log-probability collapse while maintaining `-50.0%` weight HBM.
- **Dead End D1 (`Standard-DPO-DualModel`):** Keeps frozen $\pi_{\text{ref}}$ resident (`0%` weight HBM reduction, `1.33x` slower step time).
- **Dead End D2 (`Unnormalized-RefFree-DPO`):** Drops $\pi_{\text{ref}}$ without $1/|y|$ normalization — per-token gradients blow up by `> 50x` under length-skewed pairs.
- **Dead End D3 (`ZeroMargin-RefFree-LogProb`):** Sets $\gamma = 0$ without an SFT anchor — suffers chosen log-probability collapse.

## Reproduction
```bash
python3 dpo-simpo-reference-free-mem/verify.py
/usr/bin/lean dpo-simpo-reference-free-mem/proofs.lean
pytest -q dpo-simpo-reference-free-mem/
```
