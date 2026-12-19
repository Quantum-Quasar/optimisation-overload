

- **Wave 56 Completion (4 remaining memory labs verified — `40` Lean 4 thms, `25/25` pytest):** `huffman-rans-weight-entropy-decode/`, `cxl-memory-pooling-tiered-moe/`, `gpu-unified-mem-pagefault-avoid/`, `kv-cache-dedup-content-hash-page/` — bringing the full repository to **`293` total labs** across **60 waves** (`255` Lean 4.36.0 modules, **`2,676` machine-checked theorems**, `0 sorry`, `0` custom axioms).

## Waves 61–70 — 50 Parallel Optimization Labs (Silicon, Quantization, GPU Kernels, Attention, MoE, Serving, Training, RLVR, Multimodal, Datacenter & Certs)


### Wave 61 — Silicon & Interconnects

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `hbm4-2048bit-channel-sched` | VERIFIED | 10 | hbm4-2048bit-channel-sched | [ledger](knowledge/ledgers/hbm4-2048bit-channel-sched.md) |
| `pcie7-flit-mode-p2p-dma-opt` | VERIFIED | 10 | pcie7-flit-mode-p2p-dma-opt | [ledger](knowledge/ledgers/pcie7-flit-mode-p2p-dma-opt.md) |
| `chiplet-cache-coherent-noc-mesh` | VERIFIED | 10 | chiplet-cache-coherent-noc-mesh | [ledger](knowledge/ledgers/chiplet-cache-coherent-noc-mesh.md) |
| `in-package-optical-io-serdes` | VERIFIED | 10 | in-package-optical-io-serdes | [ledger](knowledge/ledgers/in-package-optical-io-serdes.md) |
| `systolic-array-ws-os-dataflow-dp` | VERIFIED | 10 | systolic-array-ws-os-dataflow-dp | [ledger](knowledge/ledgers/systolic-array-ws-os-dataflow-dp.md) |

### Wave 62 — Sub-4-Bit Quantization

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `awq-smoothquant-channel-scale-opt` | VERIFIED | 11 | awq-smoothquant-channel-scale-opt | [ledger](knowledge/ledgers/awq-smoothquant-channel-scale-opt.md) |
| `quip-sharp-e8-lattice-quant` | VERIFIED | 10 | quip-sharp-e8-lattice-quant | [ledger](knowledge/ledgers/quip-sharp-e8-lattice-quant.md) |
| `fp8-delayed-scaling-amax-hist` | VERIFIED | 10 | fp8-delayed-scaling-amax-hist | [ledger](knowledge/ledgers/fp8-delayed-scaling-amax-hist.md) |
| `outlier-channel-fp16-split-gemm` | VERIFIED | 10 | outlier-channel-fp16-split-gemm | [ledger](knowledge/ledgers/outlier-channel-fp16-split-gemm.md) |
| `kahan-compensated-bf16-layernorm` | VERIFIED | 10 | kahan-compensated-bf16-layernorm | [ledger](knowledge/ledgers/kahan-compensated-bf16-layernorm.md) |

### Wave 63 — GPU Microarchitecture & Kernels

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `tma-async-bulk-tensor-prefetch` | VERIFIED | 10 | tma-async-bulk-tensor-prefetch | [ledger](knowledge/ledgers/tma-async-bulk-tensor-prefetch.md) |
| `warp-group-wgmma-pipeline-sched` | VERIFIED | 10 | warp-group-wgmma-pipeline-sched | [ledger](knowledge/ledgers/warp-group-wgmma-pipeline-sched.md) |
| `shared-mem-swizzle-xor-bankfree` | VERIFIED | 11 | shared-mem-swizzle-xor-bankfree | [ledger](knowledge/ledgers/shared-mem-swizzle-xor-bankfree.md) |
| `cluster-dsmem-multicast-reduce` | VERIFIED | 10 | cluster-dsmem-multicast-reduce | [ledger](knowledge/ledgers/cluster-dsmem-multicast-reduce.md) |
| `fused-swiglu-gated-mlp-tiling` | VERIFIED | 10 | fused-swiglu-gated-mlp-tiling | [ledger](knowledge/ledgers/fused-swiglu-gated-mlp-tiling.md) |

### Wave 64 — Long-Context Attention

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `paged-attention-v3-block-size-opt` | VERIFIED | 10 | paged-attention-v3-block-size-opt | [ledger](knowledge/ledgers/paged-attention-v3-block-size-opt.md) |
| `alibi-rope-hybrid-extrapolation` | VERIFIED | 10 | alibi-rope-hybrid-extrapolation | [ledger](knowledge/ledgers/alibi-rope-hybrid-extrapolation.md) |
| `sparse-landmark-anchor-attention` | VERIFIED | 10 | sparse-landmark-anchor-attention | [ledger](knowledge/ledgers/sparse-landmark-anchor-attention.md) |
| `ulysses-alltoall-head-sharding` | VERIFIED | 10 | ulysses-alltoall-head-sharding | [ledger](knowledge/ledgers/ulysses-alltoall-head-sharding.md) |
| `causal-mask-skip-triangle-tile` | VERIFIED | 10 | causal-mask-skip-triangle-tile | [ledger](knowledge/ledgers/causal-mask-skip-triangle-tile.md) |

### Wave 65 — MoE Systems

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `moe-dropless-megablocks-bcsr` | VERIFIED | 10 | moe-dropless-megablocks-bcsr | [ledger](knowledge/ledgers/moe-dropless-megablocks-bcsr.md) |
| `fine-grained-shared-expert-split` | VERIFIED | 10 | fine-grained-shared-expert-split | [ledger](knowledge/ledgers/fine-grained-shared-expert-split.md) |
| `moe-expert-offload-lru-prefetch` | VERIFIED | 10 | moe-expert-offload-lru-prefetch | [ledger](knowledge/ledgers/moe-expert-offload-lru-prefetch.md) |
| `moe-alltoall-hierarchical-2tier` | VERIFIED | 10 | moe-alltoall-hierarchical-2tier | [ledger](knowledge/ledgers/moe-alltoall-hierarchical-2tier.md) |
| `moe-aux-loss-free-capacity-ctrl` | VERIFIED | 10 | moe-aux-loss-free-capacity-ctrl | [ledger](knowledge/ledgers/moe-aux-loss-free-capacity-ctrl.md) |

### Wave 66 — Speculative Decoding & Serving

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `lookahead-jacobi-parallel-decode` | VERIFIED | 10 | lookahead-jacobi-parallel-decode | [ledger](knowledge/ledgers/lookahead-jacobi-parallel-decode.md) |
| `token-tree-attention-mask-pack` | VERIFIED | 10 | token-tree-attention-mask-pack | [ledger](knowledge/ledgers/token-tree-attention-mask-pack.md) |
| `top-p-min-p-gpu-radix-sampling` | VERIFIED | 10 | top-p-min-p-gpu-radix-sampling | [ledger](knowledge/ledgers/top-p-min-p-gpu-radix-sampling.md) |
| `disaggregated-kv-transfer-rdma-qp` | VERIFIED | 10 | disaggregated-kv-transfer-rdma-qp | [ledger](knowledge/ledgers/disaggregated-kv-transfer-rdma-qp.md) |
| `sla-priority-preempt-swap-recomp` | VERIFIED | 10 | sla-priority-preempt-swap-recomp | [ledger](knowledge/ledgers/sla-priority-preempt-swap-recomp.md) |

### Wave 67 — Distributed Training & Resilience

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `fsdp2-dtensor-per-param-shard` | VERIFIED | 10 | fsdp2-dtensor-per-param-shard | [ledger](knowledge/ledgers/fsdp2-dtensor-per-param-shard.md) |
| `diloco-local-sgd-inner-steps-opt` | VERIFIED | 10 | diloco-local-sgd-inner-steps-opt | [ledger](knowledge/ledgers/diloco-local-sgd-inner-steps-opt.md) |
| `pipeline-1f1b-interleaved-mem` | VERIFIED | 10 | pipeline-1f1b-interleaved-mem | [ledger](knowledge/ledgers/pipeline-1f1b-interleaved-mem.md) |
| `async-checkpoint-pinned-ringbuf` | VERIFIED | 10 | async-checkpoint-pinned-ringbuf | [ledger](knowledge/ledgers/async-checkpoint-pinned-ringbuf.md) |
| `ecc-sram-scrubbing-silent-error` | VERIFIED | 10 | ecc-sram-scrubbing-silent-error | [ledger](knowledge/ledgers/ecc-sram-scrubbing-silent-error.md) |

### Wave 68 — RLVR & Reasoning Search

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `ppo-gae-critic-offload-colocate` | VERIFIED | 10 | ppo-gae-critic-offload-colocate | [ledger](knowledge/ledgers/ppo-gae-critic-offload-colocate.md) |
| `best-of-n-weighted-majority-vote` | VERIFIED | 10 | best-of-n-weighted-majority-vote | [ledger](knowledge/ledgers/best-of-n-weighted-majority-vote.md) |
| `vllm-rollout-weight-sync-nccl` | VERIFIED | 10 | vllm-rollout-weight-sync-nccl | [ledger](knowledge/ledgers/vllm-rollout-weight-sync-nccl.md) |
| `dpo-simpo-reference-free-mem` | VERIFIED | 10 | dpo-simpo-reference-free-mem | [ledger](knowledge/ledgers/dpo-simpo-reference-free-mem.md) |
| `long-cot-budget-forcing-entropy` | VERIFIED | 10 | long-cot-budget-forcing-entropy | [ledger](knowledge/ledgers/long-cot-budget-forcing-entropy.md) |

### Wave 69 — Multimodal, Audio, Video & Robotics

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `vlm-visual-token-pruning-fastv` | VERIFIED | 10 | vlm-visual-token-pruning-fastv | [ledger](knowledge/ledgers/vlm-visual-token-pruning-fastv.md) |
| `diffusion-cfg-distill-half-nfe` | VERIFIED | 10 | diffusion-cfg-distill-half-nfe | [ledger](knowledge/ledgers/diffusion-cfg-distill-half-nfe.md) |
| `speech-whisper-chunk-vad-batch` | VERIFIED | 10 | speech-whisper-chunk-vad-batch | [ledger](knowledge/ledgers/speech-whisper-chunk-vad-batch.md) |
| `video-temporal-patch-3d-rope` | VERIFIED | 10 | video-temporal-patch-3d-rope | [ledger](knowledge/ledgers/video-temporal-patch-3d-rope.md) |
| `robot-diffusion-policy-ddim-100hz` | VERIFIED | 10 | robot-diffusion-policy-ddim-100hz | [ledger](knowledge/ledgers/robot-diffusion-policy-ddim-100hz.md) |

### Wave 70 — Datacenter, Compilers & Certs

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `datacenter-cdu-coolant-flow-opt` | VERIFIED | 10 | datacenter-cdu-coolant-flow-opt | [ledger](knowledge/ledgers/datacenter-cdu-coolant-flow-opt.md) |
| `gpu-cluster-gang-sched-backfill` | VERIFIED | 10 | gpu-cluster-gang-sched-backfill | [ledger](knowledge/ledgers/gpu-cluster-gang-sched-backfill.md) |
| `llm-cost-per-token-roofline-tco` | VERIFIED | 10 | llm-cost-per-token-roofline-tco | [ledger](knowledge/ledgers/llm-cost-per-token-roofline-tco.md) |
| `graph-compiler-memory-plan-ilp` | VERIFIED | 10 | graph-compiler-memory-plan-ilp | [ledger](knowledge/ledgers/graph-compiler-memory-plan-ilp.md) |
| `lean4-verified-quant-error-cert` | VERIFIED | 12 | lean4-verified-quant-error-cert | [ledger](knowledge/ledgers/lean4-verified-quant-error-cert.md) |

## Waves 71–80 — 50 Parallel Optimization Labs (Memory Fabrics, Ultra-Low-Bit Quant, Compilers, Attention/SSM, MoE, Serving, Training, Post-Training, Multimodal, Networking & Formal Certs)


### Wave 71 — Next-Gen Memory & Storage Fabrics

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `hbm4e-custom-logic-base-die-opt` | VERIFIED | 10 | hbm4e-custom-logic-base-die-opt | [ledger](knowledge/ledgers/hbm4e-custom-logic-base-die-opt.md) |
| `cxl31-type3-dynamic-capacity-kv` | VERIFIED | 10 | cxl31-type3-dynamic-capacity-kv | [ledger](knowledge/ledgers/cxl31-type3-dynamic-capacity-kv.md) |
| `nvme-of-tcp-vs-rdma-ckpt-io` | VERIFIED | 10 | nvme-of-tcp-vs-rdma-ckpt-io | [ledger](knowledge/ledgers/nvme-of-tcp-vs-rdma-ckpt-io.md) |
| `sram-onchip-double-buffer-dma` | VERIFIED | 10 | sram-onchip-double-buffer-dma | [ledger](knowledge/ledgers/sram-onchip-double-buffer-dma.md) |
| `l3-vcache-3d-stack-moe-lookup` | VERIFIED | 10 | l3-vcache-3d-stack-moe-lookup | [ledger](knowledge/ledgers/l3-vcache-3d-stack-moe-lookup.md) |

### Wave 72 — Ultra-Low-Bit & Non-Uniform Quantization

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `nf4-double-quant-block-opt` | VERIFIED | 10 | nf4-double-quant-block-opt | [ledger](knowledge/ledgers/nf4-double-quant-block-opt.md) |
| `gptq-cholesky-damping-hessian` | VERIFIED | 10 | gptq-cholesky-damping-hessian | [ledger](knowledge/ledgers/gptq-cholesky-damping-hessian.md) |
| `spinquant-cayley-rotation-opt` | VERIFIED | 11 | spinquant-cayley-rotation-opt | [ledger](knowledge/ledgers/spinquant-cayley-rotation-opt.md) |
| `int8-kv-per-token-asymmetric` | VERIFIED | 10 | int8-kv-per-token-asymmetric | [ledger](knowledge/ledgers/int8-kv-per-token-asymmetric.md) |
| `fp4-e2m1-stochastic-rounding-grad` | VERIFIED | 10 | fp4-e2m1-stochastic-rounding-grad | [ledger](knowledge/ledgers/fp4-e2m1-stochastic-rounding-grad.md) |

### Wave 73 — Compiler IR, Fusion & Codegen

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `triton-autotune-pruning-bandit` | VERIFIED | 11 | triton-autotune-pruning-bandit | [ledger](knowledge/ledgers/triton-autotune-pruning-bandit.md) |
| `xla-spmd-sharding-propagation-ilp` | VERIFIED | 10 | Exact chain ILP/DP sharding eliminates redundant inter-op AllGather resharding vs greedy per-op heuristics and achieves >5x speedup over ... | [ledger](knowledge/ledgers/xla-spmd-sharding-propagation-ilp.md) |
| `cuda-ptx-async-cp-pipeline-depth` | VERIFIED | 10 | Spill-aware cp.async stage selection hides global memory latency with >2x speedup over synchronous loads while avoiding register-spill pe... | [ledger](knowledge/ledgers/cuda-ptx-async-cp-pipeline-depth.md) |
| `torch-inductor-epilogue-fusion` | VERIFIED | 10 | Fusing pointwise epilogues directly into persistent reduction kernels cuts HBM traffic by 69.2%-73.1% and reduces kernel launches from 5 ... | [ledger](knowledge/ledgers/torch-inductor-epilogue-fusion.md) |
| `flashinfer-jit-paged-kv-dispatch` | VERIFIED | 10 | Adaptive 1-wave work-balanced JIT KV-tile splitting eliminates long-context stragglers, achieving >15x latency speedup over static 1-CTA-... | [ledger](knowledge/ledgers/flashinfer-jit-paged-kv-dispatch.md) |

### Wave 74 — Attention Variants & State-Space Hybrids

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `gqa-kv-head-replication-tp` | VERIFIED | 10 | gqa-kv-head-replication-tp | [ledger](knowledge/ledgers/gqa-kv-head-replication-tp.md) |
| `gla-gated-linear-attn-chunk-bwd` | VERIFIED | 10 | gla-gated-linear-attn-chunk-bwd | [ledger](knowledge/ledgers/gla-gated-linear-attn-chunk-bwd.md) |
| `jamba-mamba-attn-layer-ratio-opt` | VERIFIED | 10 | jamba-mamba-attn-layer-ratio-opt | [ledger](knowledge/ledgers/jamba-mamba-attn-layer-ratio-opt.md) |
| `flash-decoding-split-k-reduction` | VERIFIED | 10 | flash-decoding-split-k-reduction | [ledger](knowledge/ledgers/flash-decoding-split-k-reduction.md) |
| `flex-attention-block-mask-sparsity` | VERIFIED | 10 | flex-attention-block-mask-sparsity | [ledger](knowledge/ledgers/flex-attention-block-mask-sparsity.md) |

### Wave 75 — MoE Routing, Balancing & Kernel Co-Design

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `moe-expert-choice-padding-waste` | VERIFIED | 10 | moe-expert-choice-padding-waste | [ledger](knowledge/ledgers/moe-expert-choice-padding-waste.md) |
| `moe-grouped-gemm-cutlass-tile` | VERIFIED | 11 | moe-grouped-gemm-cutlass-tile | [ledger](knowledge/ledgers/moe-grouped-gemm-cutlass-tile.md) |
| `moe-deepep-low-latency-rdma` | VERIFIED | 10 | moe-deepep-low-latency-rdma | [ledger](knowledge/ledgers/moe-deepep-low-latency-rdma.md) |
| `moe-upcycling-dense-to-sparse` | VERIFIED | 10 | moe-upcycling-dense-to-sparse | [ledger](knowledge/ledgers/moe-upcycling-dense-to-sparse.md) |
| `moe-token-dropping-capacity-curve` | VERIFIED | 10 | moe-token-dropping-capacity-curve | [ledger](knowledge/ledgers/moe-token-dropping-capacity-curve.md) |

### Wave 76 — Inference Serving, Caching & Scheduling

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `prefix-cache-radix-eviction-lfu` | VERIFIED | 10 | prefix-cache-radix-eviction-lfu | [ledger](knowledge/ledgers/prefix-cache-radix-eviction-lfu.md) |
| `chunked-prefill-stall-free-batch` | VERIFIED | 10 | chunked-prefill-stall-free-batch | [ledger](knowledge/ledgers/chunked-prefill-stall-free-batch.md) |
| `speculative-eagle3-feature-fuse` | VERIFIED | 10 | speculative-eagle3-feature-fuse | [ledger](knowledge/ledgers/speculative-eagle3-feature-fuse.md) |
| `kv-cache-migration-live-autoscal` | VERIFIED | 10 | kv-cache-migration-live-autoscal | [ledger](knowledge/ledgers/kv-cache-migration-live-autoscal.md) |
| `lora-punica-sgmv-batch-sorting` | VERIFIED | 10 | lora-punica-sgmv-batch-sorting | [ledger](knowledge/ledgers/lora-punica-sgmv-batch-sorting.md) |

### Wave 77 — Large-Scale Distributed Training & Optimization

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `zero3-prefetch-bucket-sizing` | VERIFIED | 10 | zero3-prefetch-bucket-sizing | [ledger](knowledge/ledgers/zero3-prefetch-bucket-sizing.md) |
| `context-parallel-zigzag-ring` | VERIFIED | 10 | context-parallel-zigzag-ring | [ledger](knowledge/ledgers/context-parallel-zigzag-ring.md) |
| `adamw-8bit-blockwise-state-opt` | VERIFIED | 10 | adamw-8bit-blockwise-state-opt | [ledger](knowledge/ledgers/adamw-8bit-blockwise-state-opt.md) |
| `megatron-tp-sequence-parallel` | VERIFIED | 10 | megatron-tp-sequence-parallel | [ledger](knowledge/ledgers/megatron-tp-sequence-parallel.md) |
| `grad-clip-global-norm-fused-allr` | VERIFIED | 10 | grad-clip-global-norm-fused-allr | [ledger](knowledge/ledgers/grad-clip-global-norm-fused-allr.md) |

### Wave 78 — Post-Training, RLHF & Test-Time Compute

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `grpo-advantage-norm-length-bias` | VERIFIED | 10 | grpo-advantage-norm-length-bias | [ledger](knowledge/ledgers/grpo-advantage-norm-length-bias.md) |
| `prm-step-verification-beam-prune` | VERIFIED | 10 | prm-step-verification-beam-prune | [ledger](knowledge/ledgers/prm-step-verification-beam-prune.md) |
| `rlhf-actor-ref-weight-sharing` | VERIFIED | 10 | rlhf-actor-ref-weight-sharing | [ledger](knowledge/ledgers/rlhf-actor-ref-weight-sharing.md) |
| `rejection-sampling-pass-at-k-opt` | VERIFIED | 10 | rejection-sampling-pass-at-k-opt | [ledger](knowledge/ledgers/rejection-sampling-pass-at-k-opt.md) |
| `self-consistency-early-stop-sprt` | VERIFIED | 10 | self-consistency-early-stop-sprt | [ledger](knowledge/ledgers/self-consistency-early-stop-sprt.md) |

### Wave 79 — Multimodal, Vision, Speech & Embodied AI

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `vit-native-res-pack-seq-attn` | VERIFIED | 10 | vit-native-res-pack-seq-attn | [ledger](knowledge/ledgers/vit-native-res-pack-seq-attn.md) |
| `dit-ada-ln-zero-fused-kernel` | VERIFIED | 10 | dit-ada-ln-zero-fused-kernel | [ledger](knowledge/ledgers/dit-ada-ln-zero-fused-kernel.md) |
| `tts-flow-matching-ode-step-opt` | VERIFIED | 10 | tts-flow-matching-ode-step-opt | [ledger](knowledge/ledgers/tts-flow-matching-ode-step-opt.md) |
| `vla-action-chunking-horizon-opt` | VERIFIED | 10 | vla-action-chunking-horizon-opt | [ledger](knowledge/ledgers/vla-action-chunking-horizon-opt.md) |
| `multimodal-kv-cross-modal-evict` | VERIFIED | 10 | multimodal-kv-cross-modal-evict | [ledger](knowledge/ledgers/multimodal-kv-cross-modal-evict.md) |

### Wave 80 — Datacenter Networking, Energy & Formal Verification

| Lab | Verdict | Lean 4 Theorems | Key Finding | Ledger |
| :--- | :--- | :---: | :--- | :--- |
| `rocev2-pfc-ecn-dcqcn-tuning` | VERIFIED | 10 | rocev2-pfc-ecn-dcqcn-tuning | [ledger](knowledge/ledgers/rocev2-pfc-ecn-dcqcn-tuning.md) |
| `nvlink-sharp-in-network-reduce` | VERIFIED | 10 | nvlink-sharp-in-network-reduce | [ledger](knowledge/ledgers/nvlink-sharp-in-network-reduce.md) |
| `datacenter-ups-power-capping-sla` | VERIFIED | 10 | datacenter-ups-power-capping-sla | [ledger](knowledge/ledgers/datacenter-ups-power-capping-sla.md) |
| `formal-lean4-roofline-bounds` | VERIFIED | 12 | formal-lean4-roofline-bounds | [ledger](knowledge/ledgers/formal-lean4-roofline-bounds.md) |
| `formal-lean4-quant-dot-error` | VERIFIED | 12 | formal-lean4-quant-dot-error | [ledger](knowledge/ledgers/formal-lean4-quant-dot-error.md) |
