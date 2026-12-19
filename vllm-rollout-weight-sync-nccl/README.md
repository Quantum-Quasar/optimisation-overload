# `vllm-rollout-weight-sync-nccl`

**Wave 68 Research Lab:** Zero-copy NCCL broadcast + FP8 weight-refit pipeline synchronizing updated policy weights from training ranks to rollout engines in `< 500ms`.

## Problem Statement
In RLHF/RLVR post-training, stalling vLLM rollout engines for seconds during policy weight updates destroys cluster MFU. Disk checkpoints and CPU-staged BF16 copies blow past the `500ms` sync budget by `3x–20x`.

## Tested Pathways
- **Novel Algorithm 1 (`ZeroCopy-CUDAIPC-FP8-NCCL-Sync`):** Fuses BF16$\to$FP8 E4M3 block-scale quantization in the optimizer epilogue and broadcasts coalesced FP8 payloads over GPUDirect RDMA / CUDA IPC directly into pre-allocated vLLM weight slots (`< 500ms` on 70B–405B).
- **Novel Algorithm 2 (`Pipelined-LayerBucket-Overlap-Refit`):** Pipelines quantization, NCCL broadcast, and atomic vLLM slot refit across 16 layer buckets on concurrent CUDA streams while skipping frozen embedding/norm layers (`< 300ms` on 70B–405B).
- **Dead End D1 (`Disk-Checkpoint-Reload-Sync`):** NVMe/Lustre save + reload (`> 3,200ms`, fails 500ms SLO).
- **Dead End D2 (`HostCPU-Staging-BF16-Sync`):** PCIe GPU$\to$CPU$\to$Net$\to$CPU$\to$GPU BF16 staging (`> 1,100ms`, fails 500ms SLO).
- **Dead End D3 (`Serialized-Unfused-BF16-NCCL`):** Uncompressed BF16 NCCL with per-tensor launch/refit stalls (`>= 2.2x` slower than Alg 2; fails 500ms SLO inter-node).

## Reproduction
```bash
python3 vllm-rollout-weight-sync-nccl/verify.py
/usr/bin/lean vllm-rollout-weight-sync-nccl/proofs.lean
pytest -q vllm-rollout-weight-sync-nccl/
```
