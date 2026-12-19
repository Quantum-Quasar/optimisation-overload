# `ring-allreduce-optical-reconfig` — Topology-Aware Collective Scheduling for 100K-GPU Hybrid NVLink/Clos + OCS Clusters

**Wave 17 Research Lab** (`optimisation-overload`)

## Problem Statement

100K-GPU training clusters (`102,400` GPUs organized as `1,600` NVLink pods of `64` GPUs each, logical `40 x 40` inter-pod grid) increasingly pair fixed electrical **NVLink + Fat-Tree/Clos** fabrics with reconfigurable **Optical Circuit Switches (OCS)** driven by MEMS mirrors (`T_reconfig` in `50 us..10 ms`, optical port radix `R = 320`).

While direct 1-hop optical circuits eliminate Clos oversubscription (`2:1`) and ECMP hash-collision penalties (`1.25x`) — lifting effective per-GPU inter-pod bandwidth from `20 GB/s` to `48 GB/s` (`2.4x`) — naive per-collective optical switching thrashes on MEMS reconfiguration latency, while flat rings and radix-overflowed optical fabrics hit severe startup-latency and O-E-O hop-inflation walls.

## Compared Schedulers

1. **`Static-Clos-Ring`**: Static 1D Ring-AllReduce over Clos (and flat 100K-GPU 1D ring for Graveyard `G4`).
2. **`Naive-PerStep-OCS`**: Reconfigures MEMS OCS mirrors on every collective (`E = 1`), with no Clos fallback.
3. **`Hierarchical-2D-Clos`**: Strong SOTA electrical baseline combining intra-pod NVLink Ring (`900 GB/s`) with inter-pod Clos auto-selecting Double-Binary-Tree (`22` steps) for small latency-bound collectives and 2D Torus Ring (`156` steps) for large bandwidth-bound collectives.
4. **`OCS-EpochSched` (Novel)**: Demand-aware epoch-batched optical topology reconfiguration featuring:
   - Exact closed-form amortizing message-size threshold $M^*(E, T_{\text{reconfig}})$.
   - Zero-stall **Hybrid Clos fallback** for latency-bound collectives ($M < M^*$).
   - Radix-feasible 1-hop optical circuit synthesis (`d = 4 << R` 2D optical torus for AllReduce; greedy max-weight `d <= min(G, R)` matching + concurrent Clos tail for Sparse MoE AllToAll).

## Headline Quantitative Results

### 1. Closed-Form Break-Even Threshold $M^*(E, T_{\text{reconfig}})$ (MB)

| MEMS Reconfig $T_{\text{reconfig}}$ | $M^*(E=1)$ (Naive) | $M^*(E=20)$ (`OCS-EpochSched`) | $M^*(E=40)$ |
| :--- | ---: | ---: | ---: |
| `50 us` | `3.95 MB` | `3.13 MB` | `3.11 MB` |
| `500 us` | `11.66 MB` | `3.52 MB` | `3.30 MB` |
| `2,000 us` (2 ms) | `37.39 MB` | `4.80 MB` | `3.95 MB` |
| `10,000 us` (10 ms) | `174.62 MB` | `11.66 MB` | `7.38 MB` |

### 2. Mixed 100K-GPU LLM Training Stream (1,200 Collectives, 10 Epochs, 198.19 GB/GPU, `seed=42`)

| Scheduler | Total @ 2 ms MEMS | MEMS Reconfigs @ 2 ms | Total @ 10 ms MEMS | Clos Fallback Ops @ 10 ms |
| :--- | ---: | ---: | ---: | ---: |
| `Static-Clos-Ring` | `33,227.53 ms` | `0` (`0.0 ms`) | `33,227.53 ms` | `1,200` |
| `Hierarchical-2D-Clos` | `10,360.33 ms` | `0` (`0.0 ms`) | `10,360.33 ms` | `1,200` |
| `Naive-PerStep-OCS` | `7,195.83 ms` | `1,200` (`2,400.0 ms`) | `16,795.83 ms` | `0` |
| **`OCS-EpochSched`** | **`4,741.43 ms`** (**2.19x vs Clos, 1.52x vs Naive**) | **`10` (`20.0 ms`, -99.2%)** | **`4,844.91 ms`** (**2.14x vs Clos, 3.47x vs Naive**) | **`682`** |

### 3. Sparse MoE Expert-Parallel AllToAll (64 EP Pods, Zipfian Skew $\alpha = 1.3$, 64 MB/GPU, 2 ms MEMS, `seed=101`)

| Scheduler | Total Time (120 steps) | Mean Step Latency | MEMS Overhead | Transit Amp |
| :--- | ---: | ---: | ---: | ---: |
| `Hierarchical-2D-Clos` | `8,129.03 ms` | `67,741.95 us` | `0.00 ms` | `1.00x` |
| `Static-Clos-Ring` | `6,757.25 ms` | `56,310.40 us` | `0.00 ms` | `17.54x` |
| `Naive-PerStep-OCS` | `3,627.04 ms` | `30,225.31 us` | `240.00 ms` | `1.00x` |
| **`OCS-EpochSched`** | **`3,399.04 ms`** | **`28,325.31 us`** (**2.39x vs Clos, 1.99x vs Ring**) | **`12.00 ms` (-95.0%)** | **`1.00x`** |

## Exactness & Machine-Checked Lean 4 Proofs

- **Numerical Parity**: Discrete FP64 Ring-AllReduce (`P = 16`, `1024` elems) verifies `0` byte-volume mismatches against exact `2*(P-1)/P` conservation and `max_abs_err = 3.55e-15 < 1e-13`.
- **Lean 4 (`proofs.lean`)**: 8 pure `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s) formalizing Ring-AllReduce exact volume conservation, OCS epoch break-even dominance, naive per-step thrashing below $M^*$, epoch amortization monotonicity, hybrid Clos/OCS crossover optimality, switch-radix feasibility and O-E-O hop-inversion bound, and hierarchical 2D vs flat 1D step-count dominance.

## Reproduction Commands

```bash
$HOME/.elan/bin/lean ring-allreduce-optical-reconfig/proofs.lean
python3 ring-allreduce-optical-reconfig/verify.py
python3 -m pytest ring-allreduce-optical-reconfig/
```
