# `disaggregated-pd-kv-quant-wire`

**Wave 33 Research Lab:** Asymmetric wire-format KV quantization (INT4-channel K + INT2-g32 / FP4-E2M1-token V) for Prefill-to-Decode RDMA transfer eliminating network bottlenecks.

## Problem Statement
In disaggregated Prefill-to-Decode (P->D) serving of 70B+ models at 32K+ context, transferring BF16 KV cache (`10.74 GB` for 70B GQA-8 at $L = 32\text{K}$) over 200 Gbps RoCEv2 (`25 GB/s`) takes `430.70 ms` — exceeding total 8x B200 TP=8 prefill compute (`254.86 ms`), leaving even layer-pipelined BF16 strictly network-bottlenecked (`179.02 ms` exposed stall). Naive symmetric low-bit quantization collapses attention logits under persistent $\pm 12\sigma$ Key channel outliers.

## Pathways Tested
1. **`AsymKV-Wire-K4C-V4T-FP4` & `AsymKV-Wire-K4C-V2T-g32` (`[PROMISING]`):** Asymmetric per-channel INT4 Keys absorb $\pm 12\sigma$ channel outliers (`max_logit_err = 0.922`, softmax `TVD = 0.0438`). Paired with per-token FP4-E2M1 V (`K4C+V4T-FP4`), achieves `cos_sim = 0.98966`, `rel_L2 = 14.38%`, and `3.88x` wire compression (`10.74 -> 2.77 GB`). Paired with group-32 per-token INT2 V (`K4C+V2T-g32`), achieves `4.57x` wire compression (`10.74 -> 2.35 GB`, `cos_sim = 0.92652`, identical `TVD = 0.0438`).
2. **`LayerPipelined-RDMA-WireQuant` (`[PROMISING]`):** Overlaps layer-$l$ quantized RDMA transfer (`1.19 ms` K4C+V2T / `1.40 ms` K4C+V4T) beneath layer-$(l+1)$ prefill compute (`3.19 ms`), hiding `98.8%` of RDMA latency (`exposed_net = 1.19–1.40 ms` vs `179.02 ms` pipelined BF16 and `430.70 ms` bulk BF16) and speeding up TTFT `2.68x` vs bulk BF16 (`685.56 -> 256.05 ms`) and `1.69x` vs pipelined BF16 (`433.88 -> 256.05 ms`).
3. **`BF16-Blocking-Bulk-RDMA` (`[NOT PROMISING]`):** Exposes `430.70 ms` of pure network stall (`TTFT = 685.56 ms`). Even pipelined BF16 exposes `179.02 ms` (`t_net/L = 5.38 ms > t_comp/L = 3.19 ms`).
4. **`Sym-PerToken-INT2-KV` (`[NOT PROMISING]`):** Catastrophic attention collapse under $\pm 12\sigma$ K channel outliers (`rel_L2 = 166.26%`, `cos_sim = 0.33780`, `max_logit_err = 36.412`, `TVD = 0.6171`).
5. **`PerTensor-Static-INT4-KV` (`[NOT PROMISING]`):** At identical 4-bit payload to `K4C+V4T-FP4`, global outlier scaling degrades `rel_L2` by `3.61x` (`51.91%` vs `14.38%`) and `TVD` by `3.41x` (`0.1492` vs `0.0438`).

## Reproduction
```bash
/usr/bin/lean disaggregated-pd-kv-quant-wire/proofs.lean
python3 disaggregated-pd-kv-quant-wire/verify.py
pytest -q disaggregated-pd-kv-quant-wire/
```
