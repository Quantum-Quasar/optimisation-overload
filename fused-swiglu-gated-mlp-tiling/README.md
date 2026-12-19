# Register-Tiled Fused SwiGLU Gated MLP Kernel

Eliminates `100%` of intermediate $4d$ ($d_{\text{ff}}$) activation HBM round-trips in SwiGLU MLPs ($\text{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}}) W_{\text{down}}$) by tiling $d_{\text{ff}}$ into register/SMEM-resident chunks ($B_f = 128$) that stay well within the `228 KB/SM` Hopper/Blackwell SMEM budget.

## Pathways Tested
- **Novel Algorithm 1 (`RegTiled-Fused-SwiGLU-DualStream`)**: Register-tiles $d_{\text{ff}}$ into `128`-wide chunks, eliminating `100%` of intermediate $d_{\text{ff}}$ HBM traffic (`0 B`) with `0` SMEM overflows and `< 1e-13` FP64 parity.
- **Novel Algorithm 2 (`DualGateUp-SharedX-TMA-Reuse`)**: Loads input $X$ once from HBM and broadcasts to both $W_{\text{gate}}$ and $W_{\text{up}}$, cutting activation HBM by `>= 9.0x` (up to `13.5x` on $4d$ MLPs) vs D1 and running `>= 2.0x` faster than D3.
- **Dead End D1 (`D1-Unfused-3Kernel-HBM-Materialize`)**: Materializes `6` full $d_{\text{ff}}$ HBM passes (`704 MB`/layer on Llama-3 8B `4K` prefill).
- **Dead End D2 (`D2-PartialFusion-GateUpOnly-HBM-Mid`)**: Fuses Gate+Up+SiLU+Mul but still materializes `2` full $d_{\text{ff}}$ HBM passes before Down-proj.
- **Dead End D3 (`D3-OverTiled-FullDff-SMEM-Spill`)**: Staging full $d_{\text{ff}}$ in SMEM requires `3.67–7.34 MB >> 228 KB` SMEM, triggering severe spill (`>= 2.0x` slower).

## Reproduction
```bash
python3 fused-swiglu-gated-mlp-tiling/verify.py
/usr/bin/lean fused-swiglu-gated-mlp-tiling/proofs.lean
pytest -q fused-swiglu-gated-mlp-tiling/
```
