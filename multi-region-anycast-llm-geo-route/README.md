# Latency- and Queue-Aware Global Anycast LLM Geo-Routing (`multi-region-anycast-llm-geo-route`)

**Wave 59 — Lab 2**: Global Anycast LLM request routing across 4 GPU regions (`us-east`, `us-west`, `eu-west`, `ap-south`) balancing WAN RTT against regional GPU prefill queue depth and KV prefix-cache affinity under a 2.6x regional diurnal burst.

## Problem Statement

Pure BGP Geo-Nearest Anycast sends every user to their closest PoP, causing catastrophic queue blowups when one region experiences a diurnal spike (`rho > 1.0`). Conversely, Global-Least-Queue routing ignores WAN RTT and KV prefix-cache locality, incurring cross-oceanic latency penalties and collapsing prefix-cache hit rates.

## Headline Results (`seed=42`, `N=3,200` requests, TTFT SLO = `450 ms`)

| Policy | Verdict | Mean TTFT | P50 TTFT | P99 TTFT | SLO Attainment | Prefix Hit Rate | Mean WAN RTT | Max Region Util |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Joint-RTT-Queue-Prefix-Router` | `[PROMISING]` | **`97.3 ms`** | `94.8 ms` | **`230.3 ms`** | **`100.0%`** | `92.2%` | `35.6 ms` | `53.8%` |
| `Power-of-Two-CacheAware-Anycast` | `[PROMISING]` | **`100.4 ms`** | `97.6 ms` | **`238.0 ms`** | **`100.0%`** | `91.2%` | `34.7 ms` | `58.4%` |
| `Geo-Nearest-BGP-Anycast` | `[NOT PROMISING]` | `10,386.7 ms` | `5,075.4 ms` | `32,827.7 ms` | `43.6%` | `66.6%` | `12.7 ms` | `128.8%` |
| `Global-Least-Queue-NoRTT` | `[NOT PROMISING]` | `187.5 ms` | `179.7 ms` | `421.1 ms` | `99.8%` | `67.0%` | `91.8 ms` | `68.3%` |
| `Hash-Sticky-Prefix-Only` | `[NOT PROMISING]` | `156.9 ms` | `138.2 ms` | `350.2 ms` | `99.8%` | `100.0%` | `79.7 ms` | `65.8%` |

## Reproduction

```bash
python3 multi-region-anycast-llm-geo-route/verify.py
pytest -q multi-region-anycast-llm-geo-route/
/usr/bin/lean multi-region-anycast-llm-geo-route/proofs.lean
```
