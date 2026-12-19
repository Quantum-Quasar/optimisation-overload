# CUDA `cp.async` Multi-Stage Pipeline Depth (`cuda-ptx-async-cp-pipeline-depth`)

Models SMEM capacity, register pressure, and global-memory latency hiding for multi-stage `cp.async` GEMM pipelines, showing that spill-aware stage selection (`Algo-A1`) achieves >2x speedup over synchronous 1-stage loads (`DeadEnd-D1`) while avoiding register-spill cliffs at 7 stages (`DeadEnd-D2`).
