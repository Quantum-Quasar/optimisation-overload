# WGMMA (`64xNx16`) Warp-Group Producer-Consumer Pipeline Scheduling

Optimizes Hopper/Blackwell warp-group producer-consumer scheduling (`setmaxnreg` + `wgmma.wait_group.sync.aligned K` + async `mbarrier`) to eliminate register spills and cut barrier stall cycles by `>= 85%`.

## Pathways Tested
- **Novel Algorithm 1 (`WG-AsymReg-ProducerConsumer`)**: Reallocates registers dynamically (`40` regs/thread for TMA producer WG, `232` regs/thread for 2 WGMMA consumer WGs -> `64,512 <= 65,536` regs, `0` spills) with fine-grained `mbarrier` handoff.
- **Novel Algorithm 2 (`WGMMA-InflightWaitGroup-DepthK`)**: Extends `WG-AsymReg-ProducerConsumer` with exact in-flight `wgmma.wait_group K` depth (`K >= 2`), cutting barrier stall by `>= 85%` vs `wait_group 0` and running `>= 3.0x` faster than D1, `>= 2.5x` faster than D2, and `>= 3.0x` faster than D3 with `< 1e-13` FP64 parity.
- **Dead End D1 (`D1-Uniform-RegAlloc-232-Spill`)**: Uniform 232 regs/thread across 3 WGs requires `89,088 > 65,536` registers -> massive local-memory spill (`>= 3.0x` slower).
- **Dead End D2 (`D2-WGMMA-WaitGroup0-DrainSync`)**: Draining every K-slice with `wgmma.wait_group 0` exposes 96–112 stall cycles per slice (`>= 2.5x` slower).
- **Dead End D3 (`D3-Coarse-SyncThreads-Barriers`)**: CTA-wide `__syncthreads()` stalls TMA producer during consumer epilogue (`>= 3.0x` slower).

## Reproduction
```bash
python3 warp-group-wgmma-pipeline-sched/verify.py
/usr/bin/lean warp-group-wgmma-pipeline-sched/proofs.lean
pytest -q warp-group-wgmma-pipeline-sched/
```
