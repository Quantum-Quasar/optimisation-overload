# Single-Pass Fused GPU Radix-Select Top-K / Top-P / Min-P Sampling

Eliminates full-vocabulary $O(V \log V)$ sorting latency for $V \in [32\text{k}, 256\text{k}]$ LLM vocabularies using order-preserving IEEE-754 radix-select and single-pass adaptive dual-pivot SMEM compaction.

## Pathways Tested
- **Novel 1 (`FusedRadix-TopPMinP`)**: 11-bit SMEM radix histogram + fused Min-P log-threshold pruning; achieves **>= 4.0x** latency speedup and **>= 8x** HBM traffic reduction vs full sort with **0 mismatches** and **TVD < 1e-12**.
- **Novel 2 (`DualPivot-AdaptiveRadix`)**: Single-HBM-pass online max/softmax + adaptive SMEM survivor compaction with exact fallback; cuts HBM traffic by **> 40%** vs 2-pass radix on peaked LLM logits with **TVD < 1e-12**.
- **Dead End D1 (`FullVocab-BitonicSort`)**: Full 4-pass 32-bit sort over all $V=128\text{k}$ logits incurs `72V` bytes of HBM traffic.
- **Dead End D2 (`Fixed-Top64-Approx-TopP`)**: Truncating to Top-64 before Top-P causes **TVD > 0.50** on high-entropy flat distributions.
- **Dead End D3 (`Naive-GlobalAtomic-Histogram`)**: Unprivatized global-memory atomics suffer **> 5x** contention slowdown.

## Reproduction
```bash
/usr/bin/lean top-p-min-p-gpu-radix-sampling/proofs.lean
python3 top-p-min-p-gpu-radix-sampling/verify.py
pytest -q top-p-min-p-gpu-radix-sampling/
```
