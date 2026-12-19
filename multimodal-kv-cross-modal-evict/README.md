# `multimodal-kv-cross-modal-evict` — Multimodal KV-Cache Cross-Modal Visual-vs-Text Eviction Budget Allocation

## Problem Statement
In multi-image and video VLM inference, visual tokens occupy 80–90% of the KV cache while exhibiting heavy spatial redundancy, whereas text tokens carry dense instruction and reasoning dependencies. Under a strict `25%` KV cache budget (`75%` compression / `4.0x` memory reduction), naive length-proportional eviction starves text tokens, vision-only self-attention keeps redundant backgrounds, and recency-only visual tails cause whole-image amnesia.

This lab evaluates:
- **Novel Algorithm 1 (`CrossModal-Lagrange-BudgetAlloc`):** Discrete Lagrange marginal-attention-mass equalization across visual and text KV using text-to-vision cross-modal attention (`75%` KV reduction, `>=75%` text retention, `>1.5x` lower L2 error than proportional split, `<1e-13` exact at 100% budget).
- **Novel Algorithm 2 (`CrossModal-DualSink-AnchorH2O`):** Extends Lagrange allocation with text sink+recent protection and per-image cross-modal visual anchors (`75%` KV reduction, `>=0.95` multi-image recall, certified L2 error bound).
- **Dead End D1 (`Proportional-UniformSplit-Evict`):** Evicts `>=70%` of text KV (`>1.5x` worse L2 error).
- **Dead End D2 (`VisionSelfAttn-Only-Evict`):** Collapses cross-modal visual recall `< 0.35`.
- **Dead End D3 (`TextOnly-GreedyPin-ZeroVisual`):** Causes whole-image amnesia (`< 0.35` multi-image recall).

## Reproduction Commands
```bash
/usr/bin/lean multimodal-kv-cross-modal-evict/proofs.lean
python3 multimodal-kv-cross-modal-evict/verify.py
pytest -q multimodal-kv-cross-modal-evict/
```
