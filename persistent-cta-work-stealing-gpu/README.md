# Lock-Free GPU Persistent-CTA Dynamic Work-Stealing Queue

Eliminates tail-wave quantization, straggler SM idling, and global atomic contention on ragged MoE grouped GEMMs and variable-length FlashAttention batches across `132` Hopper SMs (`H100-SXM5`).

## Novel Algorithms & Falsified Baselines
- **Novel 1 — `LockFree-LPT-WorkSteal`**: Mega-task Split-K/Q + LPT sorting + `blockIdx.x` zero-contention initial seed + 8-GPC sharded L2 atomic queue with guided decaying chunk claims.
- **Novel 2 — `ChaseLev-TileSteal`**: Per-SM lock-free Chase-Lev work-stealing deques grouped by expert / KV-sequence for L2 weight/KV locality, popping locally (`2` cycles, zero contention) and stealing from the heaviest victim via lock-free CAS only when idle.
- **Dead End D1 — `Static-RoundRobin-Grid`**: Standard CUDA wave-quantized grid launch without LPT or stealing.
- **Dead End D2 — `FineGrain-GlobalAtomic-1x1`**: Unsorted ascending 1-tile-at-a-time single global atomic counter (hits L2 atomic serialization wall + worst-case tail straggler).
- **Dead End D3 — `Coarse-Static-Chunking`**: Fixed contiguous $N/P$ static slice per persistent CTA with no work stealing.

## Headline Results (`132` SMs, Cycle-Accurate Discrete-Event Simulator)

| Workload | `ChaseLev-TileSteal` | `LockFree-LPT` | `ChaseLev` vs D1 | `ChaseLev` vs D2 | `ChaseLev` vs D3 | `ChaseLev` L2 Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ragged-MoE-64E-Zipf` | `1510.0 cyc` | `1509.2 cyc` | `3.62x` | `6.26x` | `3.58x` | `34%` |
| `VarLen-Attn-128to16K` | `9412.7 cyc` | `9206.0 cyc` | `2.54x` | `1.99x` | `3.13x` | `57%` |
| `TailWave-133Heavy-132SM` | `2288.0 cyc` | `2448.4 cyc` | `1.92x` | `2.90x` | `2.09x` | `36%` |
| `MicroTile-MoE-Decode-2K` | `1147.7 cyc` | `1987.7 cyc` | `6.52x` | `32.75x` | `1.18x` | `81%` |

## Reproduction
```bash
/usr/bin/lean persistent-cta-work-stealing-gpu/proofs.lean
python3 persistent-cta-work-stealing-gpu/verify.py
pytest -q persistent-cta-work-stealing-gpu/
```
