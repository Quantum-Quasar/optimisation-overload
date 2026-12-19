# FlashInfer JIT Paged-KV Dispatch (`flashinfer-jit-paged-kv-dispatch`)

Models heterogeneous decode/long-context batches (128 to 16,384 tokens) on 132-SM GPUs, proving that work-balanced split-KV JIT planning (`Algo-A1`/`Algo-A2`) achieves 10x–15x+ speedup over static 1-CTA-per-request dispatch (`DeadEnd-D1`).
