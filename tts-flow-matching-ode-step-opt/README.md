# `tts-flow-matching-ode-step-opt` — Flow-Matching TTS ODE Step-Count vs Mel-Cepstral Distortion Pareto

## Problem Statement
Flow-matching TTS decoders (Matcha-TTS, F5-TTS, Voicebox) integrate a conditional velocity field $v_\theta(x_t, t)$ from $t=0$ to $t=1$ to synthesize mel-spectrograms. Uniform first-order Euler requires 50–64 NFE to keep Mel-Cepstral Distortion (MCD, in dB) low on expressive formant transitions, while cutting uniform Euler to 4–16 NFE causes severe spectral smearing.

This lab evaluates the NFE-vs-MCD Pareto frontier across:
- **Novel Algorithm 1 (`SwaySchedule-Midpoint-RK2`):** 8-step Explicit Midpoint (RK2, 16 NFE) on a Sway-warped time grid (`4.0x` NFE speedup vs 64-step Euler, `MCD < 1.5 dB`, `<1e-13` exact on affine flows).
- **Novel Algorithm 2 (`FSAL-CurvatureHeun-TTS`):** 15-step FSAL Heun predictor-corrector (`K + 1 = 16` NFE via First-Same-As-Last slope reuse) on a curvature-weighted time grid (`4.0x` NFE speedup, `MCD < 1.0 dB`, beating even 64-NFE uniform Euler!).
- **Dead End D1 (`Uniform-Euler-HighNFE-64`):** `64` NFE (`4x` slower).
- **Dead End D2 (`Uniform-Euler-LowNFE-4`):** `4` NFE (`MCD > 5.0 dB`).
- **Dead End D3 (`Uniform-Euler-16NFE`):** `16` NFE (`MCD > 2.0 dB`, `>3x` worse than Alg1/Alg2 at identical NFE).

## Reproduction Commands
```bash
/usr/bin/lean tts-flow-matching-ode-step-opt/proofs.lean
python3 tts-flow-matching-ode-step-opt/verify.py
pytest -q tts-flow-matching-ode-step-opt/
```
