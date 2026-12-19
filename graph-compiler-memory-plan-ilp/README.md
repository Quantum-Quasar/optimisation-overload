# Exact Lifetime-Interval Peak-Memory Minimization (Static Tensor-Arena Planning)

Solves ahead-of-time static tensor-arena memory planning (Dynamic Storage Allocation) for XLA/TorchInductor execution graphs, comparing exact Branch-and-Bound ILP planning and Best-Fit Skyline Compaction against standard compiler allocator dead ends.

## Pathways Tested
- **Novel Algorithm 1 (`Exact-BnB-IntervalILP-Planner`)**: Exact Branch-and-Bound over canonical left-justified skyline offsets with clique lower-bound pruning.
- **Novel Algorithm 2 (`MinGap-BestFit-Skyline-Compactor`)**: Polynomial-time critical-clique/size-ordered best-fit gap filling with downward compaction.
- **Dead End D1 (`BumpAllocator-NoReuse`)**: Linear allocation without lifetime reuse (`>= 2.4x` memory blowup).
- **Dead End D2 (`Naive-FirstFit-TopoOrder`)**: Birth-order first-fit trapped by small long-lived residual/norm tensors (`>= 15%` external fragmentation).
- **Dead End D3 (`FixedBucket-PowerOfTwo-Buddy`)**: Power-of-two rounding wastes `>= 25%` on non-power-of-2 SwiGLU/LLM buffer shapes.

## Reproduction
```bash
python3 graph-compiler-memory-plan-ilp/verify.py
pytest -q graph-compiler-memory-plan-ilp/
/usr/bin/lean graph-compiler-memory-plan-ilp/proofs.lean
```
