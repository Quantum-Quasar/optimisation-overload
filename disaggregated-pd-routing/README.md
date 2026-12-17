# Disaggregated Prefill-Decode Routing vs. Chunked-Prefill Colocation (`disaggregated-pd-routing/`)

Analytical queueing + discrete-event systems study comparing **Prefill-Decode (PD) disaggregation** (DistServe / Mooncake style) against **colocated chunked prefill** (Sarathi-Serve / vLLM V1) across 8–16 H100/B200 GPUs, GQA vs. MLA KV architectures, and 100 Gbps Ethernet / 400 Gbps IB / 900 GB/s NVLink fabrics.

## Repository Contents
- `hardware_models.py`: Sustained H100-SXM-80GB / B200-SXM-192GB roofline models, Llama-3.1-70B (GQA FP8/BF16) and DeepSeek-V3 (MLA FP8/BF16) exact KV-bytes/token specs, and interconnect latency/bandwidth specs.
- `kv_breakeven.py`: Closed-form analytical break-even model:
  - Exact two-stage layer-wise pipelined KV transfer identity: $T_{\text{TTFT}}^{\text{pipe}} = \max(T_p, T_x) + \frac{1}{N_L}\min(T_p, T_x) + t_{\text{setup}}$.
  - Critical interconnect bandwidth $B_{\text{crit}}(L_{\text{in}}) = \frac{L_{\text{in}} b_{\text{KV}}}{T_{\text{prefill}}(L_{\text{in}})}$ and Mooncake transfer-vs-recompute inversion threshold.
  - Tensor-Core ridge point $B_{\text{ridge}}$ (`224.6` tokens on H100, `213.2` on B200) governing chunk-size starvation.
  - Optimal P:D ratio $r^*(L_{\text{in}}, L_{\text{out}})$ and exact static-split stranding loss $1 - \min\!\big(\frac{r}{r^*}, \frac{1-r}{1-r^*}\big)$.
- `cluster_sim.py`: Deterministic discrete-event continuous-batching cluster simulator comparing 5 policies (`naive_fcfs`, `chunked_prefill`, `static_pd`, `dynamic_pd`, `mooncake_pool`) across Chat, Long-Context RAG, Reasoning/Codegen, and Diurnal Shift workloads.
- `run_experiments.py`: End-to-end benchmark driver printing full SLO goodput, TTFT, TPOT, and p95 Max-ITL tables (~4.7 s).
- `verify.py`: Fast (<3 s) deterministic verification and unit test suite (`pytest`).
- `claim.json`: Machine-readable verification contract per `knowledge/SCHEMA.md`.

## Quick Reproduction
```bash
# 1. Run deterministic verification suite (<3s)
python3 -m pytest -q verify.py

# 2. Print exact analytical KV-transfer break-even & stranding tables
python3 kv_breakeven.py

# 3. Run full 8-16 GPU cluster simulation benchmark (~5s)
python3 run_experiments.py
```

## Key Verified Takeaways
1. **No Universal Winner — Workload & Fabric Govern the Frontier:**
   - On **8× B200 Long-Context RAG (8K–64K prompts, shared corpus)** over 400G IB, **Mooncake-style disaggregated KVCache pool** achieves the highest joint SLO goodput (`90.8%` SLO, `2.23 req/s`) and **25% lower p95 TPOT** (`13.9 ms` vs. `18.6 ms` for `cp_256`).
   - Under **Diurnal Workload Shifts (RAG $\to$ Chat $\to$ Reasoning)**, **colocated chunked prefill (`C=512`)** achieves `98.6%` SLO (`21.79 req/s`) with zero pool stranding, while **Mooncake Pool** (`86.8%` SLO, `19.19 req/s`, **5.09×** vs. Static PD 4:4) and **Dynamic Elastic PD** (`67.6%`, `14.94 req/s`, **3.96×** vs. Static PD 4:4) rescue disaggregation from static-split collapse (`17.1%` for 4:4, `0.2%` for 2:6).
2. **Verified `[NOT PROMISING]` Dead Ends:**
   - **Static PD Ratio under Diurnal Shifts**: Optimal $r^*$ swings **$15.3\times$** from `0.061` (Reasoning) to `0.936` (32K RAG); static 2:6 / 4:4 splits collapse to `0.2%` / `17.1%` SLO.
   - **Blocking KV Transfer over 100G Eth on Long-Context GQA**: Cuts H100 SLO to `72.2%` (`p95 TTFT = 9.33 s` vs. `6.36 s` pipelined, `96.3%` SLO) and crushes B200 GQA BF16 to `13.0%` SLO (`24.30 s` p95 TTFT vs. `1.27 s` / `100%` SLO for DeepSeek-V3 MLA).
   - **Tiny Chunk Sizes ($C \le 128$)**: Fall below the H100/B200 Tensor-Core ridge point (`213–225` tokens), inflating p50 TTFT by `3.05×` at `C=64` (`70.5%` SLO vs. `100%` at `C=256`).
   - **Ungated Mooncake Remote Fetch on 100G Eth (B200 GQA BF16)**: Suffers transfer-vs-recompute inversion (`0.122 s` wire vs. `0.112 s` recompute at 4K); gating restores `+15.0%` goodput (`59.4%` $\to$ `68.3%`), while 400G IB unlocks `100%` SLO (`5.09×` lower p50 TTFT).
