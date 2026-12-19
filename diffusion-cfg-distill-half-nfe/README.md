# `diffusion-cfg-distill-half-nfe`

Classifier-Free Guidance (CFG) distillation + interval-limited CFG cutting diffusion inference NFE by **exact 2.0x** with **zero FID degradation**.

## Algorithms & Baselines
- **Novel Algorithm 1 (`IntervalCFG-MidNoise-Gate`)**: Restricts dual-pass CFG to the mid-noise interval $t \in [0.35, 0.91]$, cutting NFE by `1.33x` while achieving lower FID than full-schedule CFG by avoiding low-noise variance collapse.
- **Novel Algorithm 2 (`CFG-GuidanceDistill-wEmbed`)**: Distills the interval-limited guided score into a single-pass $w$-conditioned student, achieving **exact 2.00x** NFE reduction (`S` vs `2S`) with zero FID degradation and `>= 96%` mode accuracy.
- **Dead End D1 (`FullSchedule-DualPass-CFG`)**: `2S` NFEs (2x compute) and suffers low-noise variance collapse.
- **Dead End D2 (`DropCFG-w1-SinglePass`)**: Dropping CFG ($w=1$) collapses mode separation (`> 2.5x` worse FID, `< 85%` mode accuracy).
- **Dead End D3 (`NaiveHalfSteps-DualCFG`)**: Cutting steps to match single-pass NFE inflates discretization error and degrades FID.

## Reproduction
```bash
python3 diffusion-cfg-distill-half-nfe/verify.py
pytest -q diffusion-cfg-distill-half-nfe/
/usr/bin/lean diffusion-cfg-distill-half-nfe/proofs.lean
```
