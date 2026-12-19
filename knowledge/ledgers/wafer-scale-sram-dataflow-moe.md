# Ledger: Wafer-Scale On-Chip SRAM Spatial Dataflow for Ultra-Low-Latency MoE Decoding
- **Directory:** `wafer-scale-sram-dataflow-moe/`
- **Audit Section(s):** Wave 27 — Wafer-Scale On-Chip SRAM Spatial Dataflow for MoE Decoding
- **Verification Contract:** `python3 wafer-scale-sram-dataflow-moe/verify.py` (`PASS`)
- **Last Updated:** Wave 27 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`XY-Wormhole-AffinityPlace`** (Centrality + Co-Activation Placement + 1-VC XY-Wormhole) | `[PROMISING]` | `0` deadlocks (`4/4` delivered on 4-cycle stress test); `-34.1%` avg hops (`4.20` vs `6.37`), `-29.6%` peak link load (`152` vs `216` flits), `-24.8%` makespan (`191` vs `254` cyc) at $B=64, \alpha=1.2$ | Exact (`0` deadlocks, minimal Manhattan hops; Lean 4 proved) | Requires static or epoch-profiled expert popularity/co-activation; dynamic burst shifts need periodic remapping |
| **`Systolic-WS-StreamMoE`** (Zero-HBM Weight-Stationary Systolic MoE Pipeline) | `[PROMISING]` | `0.0 B` HBM weight traffic (vs `50.3–755.0 MB/layer`); `10.02×` ($B=1$: `2.70` vs `27.02 µs`), `11.88×` ($B=4$: `5.44` vs `64.59 µs`), `7.05×` ($B=16$), `4.13×` ($B=64$) iso-compute speedup; `38.91×–38.97×` lower memory energy | Exact FP64 parity (`max_abs_err = 6.245e-17 < 1e-12`) | Bounded by wafer SRAM capacity wall (`B_max(8K) = 64`, `B_max(32K) = 16` on `64 GB` wafer with `48 GB` pinned weights) |
| **`Adaptive-1VC-Wormhole`** (Unconstrained Shortest-Path Routing on 1 VC) | `[NOT PROMISING]` | Deterministic 4-cycle buffer wait-for deadlock (`cycle_len=4`, `0/4` packets delivered, `0.0%` throughput) | Exact cycle-level & Lean 4 counterexample | Allowing both $X \to Y$ and $Y \to X$ turns on 1 VC creates cyclic CDG (`E -> N -> W -> S -> E`) |
| **`RowMajor-Corner-Placement`** (Skew-Blind Static Placement under Zipf $\alpha \ge 1.0$) | `[NOT PROMISING]` | `1.52×` higher avg hops (`6.37` vs `4.20`), `1.42×` higher peak link load (`216` vs `152` flits), `1.33×` slower NoC makespan (`254` vs `191` cyc) at $B=64, \alpha=1.2$ | Exact cycle-level flit simulation | Pins hottest Zipfian experts at corner `(0,0)`, maximizing worst-case distance (`N-1`) and corner link congestion |
| **`HBM3e-Weight-Streaming-Decode`** (Off-Chip HBM3e MoE Decode at $B=1\text{--}16$) | `[NOT PROMISING]` | `7.05×–11.88×` slower per layer (`27.02–117.17 µs` vs `2.70–16.62 µs`) and `38.94×–38.97×` higher memory energy than iso-compute wafer SRAM | Exact roofline + calibrated energy model | Low-batch MoE operational intensity ($I = B \ll I^*$) stalls compute engine behind `3.35 TB/s` HBM3e bandwidth and `390 fJ/bit` off-chip reads |

## Reusable Verified Primitives (For Other Problems)
- **`XY-Channel-Acyclic-Rank` (`wafer-scale-sram-dataflow-moe/proofs.lean`: `xy_turn_acyclic_rank_strict`, `xy_path_irreflexive`)**: Explicit Lean 4 `Nat` channel rank $\phi_N(x, y, d)$ proving strict acyclicity (100% deadlock freedom) of 1-VC Dimension-Order XY-wormhole routing on any $N \times N$ 2D mesh.
- **`Affinity-Center-2D-Placement` (`wafer-scale-sram-dataflow-moe/simulator.py`: `place_experts_affinity_center`)**: $O(E \log E)$ greedy centrality + pairwise co-activation placement kernel reducing average Manhattan hops by `34.1%` and peak link load by `29.6%` under Zipfian MoE skew.
- **`Wormhole-vs-SF-Pipeline-Bounds` (`wafer-scale-sram-dataflow-moe/proofs.lean`: `wormhole_strictly_beats_store_and_forward`, `systolic_ws_pipeline_strictly_beats_serial`)**: Reusable Lean 4 dominance bounds proving wormhole flit pipelining ($H + L - 1 < H \cdot L$) and weight-stationary systolic wave pipelining ($(P+Q-1)+(B-1) < B(P+Q)$).
- **`Wafer-SRAM-Capacity-Wall` (`wafer-scale-sram-dataflow-moe/simulator.py`: `compute_sram_capacity_wall` & `proofs.lean`: `sram_capacity_wall_feasibility`)**: Exact feasibility bound $E \cdot W_{\text{exp}} + B \cdot L_{\text{ctx}} \cdot K_{\text{tok}} \le C_{\text{wafer}}$ for zero-spill wafer-scale deployment.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Unconstrained 1-VC adaptive shortest-path wormhole routing on a 2D mesh (permitting both $X \to Y$ and $Y \to X$ turns to avoid local link contention).
  - **`breaks_at`:** Any 4-packet cyclic traffic pattern (e.g., 4 concurrent worms turning `E -> N -> W -> S -> E` on a $4 \times 4$ mesh with 1 VC) produces a deterministic `cycle_len = 4` wait-for deadlock and `0/4` delivered packets (`0.0%` throughput).
  - **`salvage`:** Shortest-path Manhattan routing remains optimal for hop count when restricted to acyclic turn models (XY, West-First, or Odd-Even) or paired with $\ge 2$ virtual channels including a deadlock-free escape VC.
  - **`closeness`:** Adding 1 dedicated XY-ordered escape virtual channel (`2 VCs` total) breaks the 4-cycle and restores deadlock freedom at the cost of $2\times$ router buffer SRAM.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Skew-blind row-major / static corner expert placement (`e -> (e % N, e // N)`) on an $8 \times 8$ wafer mesh under Zipfian MoE routing.
  - **`breaks_at`:** Zipfian skew $\alpha \ge 1.0$ at $B = 64$: hot experts pinned near `(0, 0)` inflate average hops by `1.52×` (`6.37` vs `4.20`), peak link load by `1.42×` (`216` vs `152` flits), and NoC makespan by `1.33×` (`254` vs `191` cycles).
  - **`salvage`:** Row-major indexing is simple and zero-overhead under strictly uniform traffic ($\alpha = 0.0$) with no pairwise co-activation.
  - **`closeness`:** Only competitive when $\alpha \approx 0.0$ (uniform load-balanced auxiliary-loss MoE); under any realistic Zipfian skew ($\alpha \ge 0.8$), `XY-Wormhole-AffinityPlace` strictly dominates.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Off-chip HBM3e weight-streaming MoE decoding at low batch sizes ($B \in \{1, 4, 16\}$) on an iso-compute (`1.98 PFLOP/s`, `3.35 TB/s`) GPU.
  - **`breaks_at`:** Low-batch sparse decode ($B \le 16$): reading `50.3–352.3 MB/layer` of active FP8 expert weights from `3.35 TB/s` HBM3e at `390 fJ/bit` incurs `27.02–117.17 µs/layer` (`7.05×–11.88×` slower than wafer-scale SRAM) and `38.94×–38.97×` higher memory energy.
  - **`salvage`:** HBM3e excels once batch size or context length exceeds the wafer SRAM capacity wall (`B > 64` at `8K` context or `B > 16` at `32K` context on `64 GB` SRAM), where HBM3e capacity (`80–192 GB/GPU`) avoids off-wafer spill.
  - **`closeness`:** Hybrid disaggregated serving (wafer-scale SRAM for ultra-low-latency $B \le 16$ decode + HBM3e/CXL tier for long-context KV overflow) captures both regimes.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `XY-Wormhole-AffinityPlace` with dynamic hot-expert replication (cloning the top-2 Zipfian experts across 2–4 central tiles) to eliminate the single-cluster compute bottleneck at $B \ge 64, \alpha = 1.5$.
- [ ] Formalize 2-VC adaptive routing with an XY escape channel in `proofs.lean` and quantify router SRAM area vs tail-latency trade-off.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 27 (Wafer-Scale SRAM MoE):** `[Empirical Note — Promising]` Pinning a 64-expert FP8 SwiGLU MoE (`48 GB`) in wafer-scale on-chip SRAM with `XY-Wormhole-AffinityPlace` + `Systolic-WS-StreamMoE` eliminates 100% of HBM weight traffic (`0.0 B` vs `50.3–755.0 MB/layer`), achieves exact FP64 parity (`6.245e-17`), guarantees `0` deadlocks (Lean 4 proved), cuts NoC hops by `34.1%` vs row-major placement, and delivers `10.02×–11.88×` iso-compute low-batch ($B=1\text{--}4$) speedup with `38.97×` lower memory energy vs HBM3e GPU up to the exact SRAM KV capacity wall (`B_max(32K) = 16`).
- **Wave 27 (Wafer-Scale SRAM MoE):** `[Empirical Note — Not Promising / Falsified]` Unconstrained 1-VC adaptive wormhole routing deterministically deadlocks (`cycle_len = 4`, `0/4` delivered); row-major placement inflates hops `1.52×` under Zipf $\alpha = 1.2$; off-chip HBM3e weight streaming stalls low-batch MoE decode by `7.05×–11.88×` at `38.97×` memory energy cost.
