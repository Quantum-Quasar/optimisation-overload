# Formal Proofs — XLA GSPMD Sharding Propagation ILP

All 10 theorems are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, `0 sorry`, `0` custom axioms):
- `allGather_le_tensor`: Resharding AllGather volume never exceeds full tensor size.
- `sharded_mem_le_replicated` & `sharded_mem_monotone_devices`: Per-device activation memory decreases monotonically with device count $p$.
- `reshard_eliminated_strict_drop`: Eliminating redundant inter-op resharding strictly reduces end-to-end latency.
- `memory_cap_preserved`: Sharding any tensor of size $m \le 	ext{cap} \cdot p$ guarantees compliance with HBM cap.
