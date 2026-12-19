# Ledger: Coherent 2D Torus/Mesh NoC Snoop Filtering & Deadlock-Free VC Allocation
- **Directory:** `chiplet-cache-coherent-noc-mesh/`
- **Audit Section(s):** `Wave 61 — Coherent 2D Torus/Mesh NoC Snoop Filtering & Deadlock-Free VC Allocation`
- **Verification Contract:** `python3 chiplet-cache-coherent-noc-mesh/verify.py` (`PASS`), `/usr/bin/lean chiplet-cache-coherent-noc-mesh/proofs.lean` (`PASS`), `pytest -q chiplet-cache-coherent-noc-mesh/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 61 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Bloom-CoarseDir-SnoopFilter`** | `[PROMISING]` | Cuts 64-die snoop traffic by `>= 5.0x` with `0` false negatives, `< 1e-13` FP64 parity, and `0` deadlocks. | Exact (`0` FN, `< 1e-13`) | 2D mesh still pays `~1.33x` longer average hop count than 2D torus |
| **`Dally-Dateline-ProtocolVC-Alloc`** | `[PROMISING]` | Certifiably deadlock-free (`6` VCs: 2 dateline × 3 protocol) 2D torus beating Alg 1 by `>= 1.20x` miss latency, cutting flits `>= 3.0x` vs D1, and beating D3 by `>= 1.5x`. | Exact (acyclic CDG) | Requires `6` hardware VCs per router port |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving strict VC-rank acyclicity, Bloom monotonicity, and torus hop dominance for all `K >= 4`. | Exact (machine-checked) | Unconditional over exact natural & bitwise arithmetic |
| **Dead End D1: `Broadcast-AllChiplet-Snoop`** | `[NOT PROMISING]` | Sends `N - 1` snoops per miss (`>= 3.0x–7.0x` flit amplification vs Alg 2). | Exact baseline | $O(N^2)$ aggregate snoop traffic saturates bisection BW |
| **Dead End D2: `SingleVC-SharedProtocol-Torus`** | `[NOT PROMISING]` | Provably deadlocks (`deadlock_free = False` on explicit CDG DFS cycle checker). | Exact counterexample | Wrap-around ring + `REQ -> FWD -> RESP` share 1 VC |
| **Dead End D3: `NonTorus-Mesh-XY-NoFilter`** | `[NOT PROMISING]` | Suffers both longer 2D mesh diameter and broadcast snoop congestion (`>= 1.5x` slower miss latency). | Exact | Worse on both hop count and snoop flit count |

## Reusable Verified Primitives (For Other Problems)
- **`check_cdg_deadlock_free` & `BloomSnoopFilter`** (`chiplet-cache-coherent-noc-mesh/simulator.py`): Explicit CDG DFS deadlock verifier and zero-false-negative Bloom snoop filter.
- **Lean 4.36.0 NoC Theorems (`chiplet-cache-coherent-noc-mesh/proofs.lean`)**: 10 zero-dependency theorems (`dateline_wrap_strictly_increases_rank`, `protocol_transition_strictly_increases_rank`, `torus_beats_mesh_for_all_k_ge_4`, `bloom_bit_monotone`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Broadcast LLC miss snoops to all `N - 1` chiplets without directory filtering.
  - **`breaks_at`:** At `N = 16..64` chiplets with `2–3` active sharers per line, broadcast amplifies NoC flits by `>= 3.0x–7.0x`, congesting bisection links.
  - **`salvage`:** 2D torus dateline VC routing remains deadlock-free.
  - **`closeness`:** Add 32-bit per-line Bloom directory snoop filters at home nodes (`Bloom-CoarseDir-SnoopFilter`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Run coherent MESI traffic over a 2D torus using a single shared virtual channel (`1` VC).
  - **`breaks_at`:** Explicit CDG cycle exists for every torus dimension `K >= 3` both along wrap-around rings and across `REQ -> FWD -> RESP` protocol dependencies (`deadlock_free = False`).
  - **`salvage`:** Physical 2D torus wiring is unchanged.
  - **`closeness`:** Partition router buffers into `6` VCs (`2` Dally dateline VCs × `3` protocol classes: `Dally-Dateline-ProtocolVC-Alloc`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Use non-torus 2D mesh XY routing without directory snoop filtering.
  - **`breaks_at`:** Mesh average hop distance `2(K^2-1)/(3K)` exceeds torus `K/2` by `~1.33x` while broadcast snoops multiply flits by `> 5x` on 8×8 (`>= 1.5x` slower miss latency).
  - **`salvage`:** XY routing itself is deadlock-free on a mesh.
  - **`closeness`:** Upgrade to 2D torus with `Dally-Dateline-ProtocolVC-Alloc` and Bloom snoop filtering.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Dally-Dateline-ProtocolVC-Alloc` with adaptive minimal-path load balancing on 3D stacked chiplet tori (`4x4x4` = 64 dies).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 61 (Chiplet Coherent 2D Torus/Mesh NoC):** `[Empirical Note — Promising]` `Bloom-CoarseDir-SnoopFilter` and `Dally-Dateline-ProtocolVC-Alloc` cut 64-die snoop traffic by `>= 5.0x` with 0 false negatives, `< 1e-13` FP64 parity, certifiable 6-VC CDG deadlock freedom, and `10` Lean 4.36.0 proofs (`chiplet-cache-coherent-noc-mesh/`).
- **Wave 61:** `[Empirical Note — Not Promising / Falsified]` Broadcast snoop flooding (`>= 3.0x–7.0x` flit blowup), single-VC torus routing (provable CDG deadlock), and unfiltered 2D mesh XY (`>= 1.5x` slower) are falsified (`chiplet-cache-coherent-noc-mesh/`).
