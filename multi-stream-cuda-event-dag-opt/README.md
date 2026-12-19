# `multi-stream-cuda-event-dag-opt`

Critical-path list-scheduling of multi-stream CUDA event DAGs maximizing `COMPUTE` / `COPY` / `COLLECTIVE` hardware engine concurrency without stream starvation or stream explosion.

## Problem & Algorithms
- **Novel Algorithm 1 (`CP-EventDAG-ListSched`)**: Exact bottom-level critical-path list scheduling onto 3 dedicated engine streams (`S_COMPUTE`, `S_COPY`, `S_COLLECTIVE`) paired with exact transitive reduction of cross-stream `cudaEventRecord`/`cudaStreamWaitEvent` edges (`8` minimal events vs up to `42` in D3).
- **Novel Algorithm 2 (`SlackAware-StreamPool-Opt`)**: Slack-aware bounded stream pool (`<= 4` streams, splitting independent `COMPUTE` ops across 2 lanes) eliminating head-of-line blocking on `MoE-4MB-AllToAll` (`2.08x` overlap) and `PD-KV-DualGEMM` (`2.26x` overlap).
- **Falsified Dead Ends**:
  - `D1` (`Single-Default-Stream`): Serializes all ops on stream 0 (`1.00x` overlap, `1.89x–2.26x` slower).
  - `D2` (`Naive-BFS-GlobalBarrier`): Stage-level `cudaDeviceSynchronize` barriers (`1.68x–2.24x` slower).
  - `D3` (`Unbounded-PerOp-Stream-Explosion`): Fresh stream per op + redundant ancestor events (`12` streams, up to `42` events, `1.30x–1.52x` slower).

## Headline Results
| Benchmark | CP-ListSched | SlackAware-Pool | D1 (Single) | D2 (Barrier) | D3 (Explosion) | Best vs D1 / D2 / D3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FSDP-4Layer-Overlap` | `261.0 us` | `265.5 us` | `492.0 us` | `528.0 us` | `356.5 us` | `1.89x / 2.02x / 1.37x` |
| `MoE-4MB-AllToAll` | `270.0 us` | `225.0 us` | `468.0 us` | `504.0 us` | `343.0 us` | `2.08x / 2.24x / 1.52x` |
| `PD-KV-DualGEMM` | `205.5 us` | `187.5 us` | `424.0 us` | `342.0 us` | `245.5 us` | `2.26x / 1.82x / 1.31x` |
| `AsyncCkpt-GradAR` | `237.5 us` | `242.0 us` | `528.0 us` | `398.0 us` | `309.0 us` | `2.22x / 1.68x / 1.30x` |

## Reproduction
```bash
/usr/bin/lean multi-stream-cuda-event-dag-opt/proofs.lean
python3 multi-stream-cuda-event-dag-opt/verify.py
pytest -q multi-stream-cuda-event-dag-opt/
```
