# `inference-pricing-sla-queue-econ`

Multi-tier priority-queue (Realtime vs Flex vs Batch) token pricing and capacity-reservation mechanism design maximizing datacenter Revenue per Watt across a 10 MW AI inference facility.

## Problem Statement
A 10 MW inference datacenter (`12,500` GPUs @ `0.80 kW` peak / `0.30 kW` idle floor) faces 3.5:1 diurnal Realtime demand alongside elastic Flex and 24h-SLA Batch workloads. Flat FIFO pricing triggers head-of-line SLO violations and prices out Batch valley-fill, while hard static partitions burn static idle power during off-peak troughs and drop peak Realtime traffic.

## Pathways Tested
- **Algo 1 (`PowerShadow-VCG-Priority-Pricing`) `[PROMISING]`**: IC/IR 3-tier menu (`$4.50` RT / `$1.95` Flex / `$0.88` Batch per 1M tok) + strict preemptive priority queue (`RT > Flex > Batch`).
- **Algo 2 (`ValleyFill-Capacity-Reservation-DP`) `[PROMISING]`**: Dynamic statistical-multiplexing RT headroom reservation + peak shadow-price Flex multiplier + 24h Batch backlog valley-filling up to the 10 MW power envelope.
- **F1 (`Flat-FIFO-SingleTier-Pricing`) `[NOT PROMISING]`**: Uniform `$1.85/1M tok` flat price + single FIFO queue.
- **F2 (`Static-Partition-NoPreempt`) `[NOT PROMISING]`**: Hard 50% RT / 25% Flex / 25% Batch GPU split with zero cross-tier borrowing.

## Headline Quantitative Results (10 MW Datacenter, 168h Trace, Seed `20261218`)

| Method | Net Revenue (168h) | Rev / Provisioned kW-hr | Rev / Consumed kW-hr | RT SLO Compliance | Avg Power Util | Batch Served | IC? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ValleyFill-Capacity-Reservation-DP` (Algo 2) | **$7,203,115** | **$4.2876** (+173.8% vs F1) | $4.5029 | **100.0%** | **95.22%** | **1,582.3 B** | Yes |
| `PowerShadow-VCG-Priority-Pricing` (Algo 1) | $6,850,440 | $4.0776 (+160.4% vs F1) | **$4.5342** | **100.0%** | 89.93% | 1,234.7 B | Yes |
| `Static-Partition-NoPreempt` (F2) | $6,306,431 | $3.7538 | $4.3204 | 93.18% | 86.89% | 1,155.0 B | Yes |
| `Flat-FIFO-SingleTier-Pricing` (F1) | $2,631,047 | $1.5661 | $2.2024 | 91.97% | 71.11% | 0.0 B | No |

- **Lean 4 Proofs:** 9 theorems verified in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms).

## Reproduction
```bash
/usr/bin/lean inference-pricing-sla-queue-econ/proofs.lean
python3 inference-pricing-sla-queue-econ/verify.py
pytest -q inference-pricing-sla-queue-econ/
```
