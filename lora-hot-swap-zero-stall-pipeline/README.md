# Asynchronous Double-Buffered LoRA Adapter Hot-Swapping (`lora-hot-swap-zero-stall-pipeline`)

**Wave 59 — Lab 4**: Asynchronous double-buffered PCIe/NVLink LoRA adapter hot-swapping hiding **100.0%** of steady-state adapter load latency behind active 70B decode batches (`99.9%` of zero-swap oracle throughput, `0` race hazards).

## Problem Statement

Serving 64 multi-tenant rank-32 LoRA adapters (`48 MB` each) over a 16-slot HBM cache forces frequent PCIe H2D swaps (`28 GB/s`). Synchronous blocking swaps stall decode by `1.96 ms/step` (`11.7%` throughput loss), single-buffer async introduces read-write race hazards requiring serialization, and zero-cache cold reloads saturate PCIe (`601.6 GB`) and cut throughput by `55.3%`.

## Headline Results (`seed=42`, `1,200` decode steps, `B=16`, 64 Zipf tenants)

| Policy | Verdict | Mean Step | Exposed DMA Stall | Latency Hidden | Throughput | Oracle Eff. | HBM Hit Rate | PCIe Traffic |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DoubleBuffered-AsyncDMA-LoRA-Pipeline` | `[PROMISING]` | **`14.86 ms`** | **`0.00 ms`** | **`100.0%`** | **`1,076.4 tok/s`** | **`99.9%`** | `89.3%` | `64.3 GB` |
| `SLRU-Pinned-Lookahead-Prefetch` | `[PROMISING]` | `14.90 ms` | `0.03 ms` | **`99.2%`** | **`1,073.9 tok/s`** | **`99.7%`** | `75.7%` | `146.2 GB` |
| `Sync-Blocking-Swap-PerStep` | `[NOT PROMISING]` | `16.81 ms` | `1.96 ms` | `0.0%` | `951.8 tok/s` | `88.3%` | `89.3%` | `64.3 GB` |
| `SingleBuffer-Async-RaceHazard` | `[NOT PROMISING]` | `16.82 ms` | `1.98 ms` | `0.0%` | `951.0 tok/s` | `88.3%` | `89.3%` | `64.3 GB` |
| `ZeroCache-ColdReload-AllRequests` | `[NOT PROMISING]` | `33.19 ms` | `18.34 ms` | `0.0%` | `482.1 tok/s` | `44.7%` | `0.0%` | `601.6 GB` |

## Reproduction

```bash
python3 lora-hot-swap-zero-stall-pipeline/verify.py
pytest -q lora-hot-swap-zero-stall-pipeline/
/usr/bin/lean lora-hot-swap-zero-stall-pipeline/proofs.lean
```
