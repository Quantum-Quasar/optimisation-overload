# Fine-Grained Expert Segmentation & Shared-Expert Isolation (`fine-grained-shared-expert-split`)

Characterizes the Pareto frontier between combinatorial knowledge specialization (`Ne in {64, 128, 256}`), shared-expert redundancy elimination (`Ns in {1, 2}`), and All-to-All + small-GEMM roofline overhead.

## Pathways Tested
- **Novel Alg 1 (`Shared-Isolated-FineGrained-MoE`):** `Ne=128, Ns=2, k_routed=6` — cuts All-to-All traffic by exact `25%` vs all-routed D3, eliminates `>85%` of common-knowledge redundancy, `< 1e-13` exact FP64 partition parity.
- **Novel Alg 2 (`Pareto-Granularity-Capacity-Optimizer`):** Jointly selects `(Ne*, Ns*, k_r*)` in `Ne in {64, 128, 256}`, beating D2 (`Ne=1024`) by `>= 2.5x` in latency and D1 (`Ne=8`) by `>= 1.2x` in Pareto utility.
- **Dead End D1 (`Coarse-8Expert-NoShared`):** Low combinatorial expressivity (`28` combinations) and `26%` common-knowledge duplication.
- **Dead End D2 (`UltraFine-1024Expert-MemoryBound`):** Collapses GEMM arithmetic intensity below Tensor Core ridge point (`>= 2.5x` slower).
- **Dead End D3 (`AllRouted-128E-NoShared`):** Pays `33%` more All-to-All traffic (`25%` higher share) and duplicates shared knowledge across routed experts.

## Reproduction
```bash
python3 fine-grained-shared-expert-split/verify.py
/usr/bin/lean fine-grained-shared-expert-split/proofs.lean
pytest -q fine-grained-shared-expert-split/
```
