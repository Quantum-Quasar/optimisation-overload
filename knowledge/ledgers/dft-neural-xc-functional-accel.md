# Ledger: Neural Exchange-Correlation Functional & Cell-Linked MLIP Accelerating Ab Initio DFT 1000x
- **Directory:** `dft-neural-xc-functional-accel/`
- **Audit Section(s):** `Sec 9.5 (Wave 48-49 — Scientific AI)`
- **Verification Contract:** `python3 dft-neural-xc-functional-accel/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `CellLinked-HalfShell-MLIP` | `[PROMISING]` | `74,565x` (`N=256`) & `298,262x` (`N=512`) vs KS-DFT; `23.3x` vs $O(N^2)$ at `N=2048` | Yes (`F_err=1.77e-16`, `|sumF|=2.12e-15`) | 13-cell forward half-shell + smooth cosine cutoff gives exact $O(N)$ conservative forces |
| `ExactConstraint-Neural-XC` | `[PROMISING]` | `0.00e+00` UEG err, `max_F=1.3570 < 2.273`, `v_rho` FD `1.51e-09` | Yes (exact constraints + analytic grad) | Zero-bias $\tanh(u^2)$ head guarantees UEG & Lieb-Oxford everywhere; fuses over grid batches |
| `AllPairs-N2-NeighborList` | `[NOT PROMISING]` | `23.30x` slower than cell-linked at `N=2048` | Yes (reference) | Quadratic $O(N^2)$ pair scan wastes distance checks beyond $r_c$ |
| `NonConservative-DirectForce-MLP` | `[NOT PROMISING]` | `3.203 eV` closed-loop work, `4.076` net momentum err | No (breaks NVE) | Non-zero curl $\nabla\times F \neq 0$ injects/drains energy in MD |
| `HardCutoff-Unshifted-MLIP` | `[NOT PROMISING]` | `1293.69` FD force-energy impulse err at $r_c$ | No (discontinuous) | Step drop at $r_c$ creates $\delta$-function impulse breaking symplectic integration |

## Reusable Verified Primitives (For Other Problems)
- **`13-Cell Forward Half-Shell Periodic Cell-List`**: $O(N)$ spatial hash with $w \ge r_c$ and exact Newton-3rd-law force accumulation (`dft-neural-xc-functional-accel/simulator.py:mlip_cell_linked_half_shell`, Lean Theorems 1, 2, 5, 8).
- **`Zero-Bias Bounded-Tanh Exact-Constraint Head`**: $1 + (F_{\max}-1)\tanh(u(x)^2)$ with $x_{\text{ref}}=0$ enforces exact boundary value + strict upper ceiling simultaneously (`simulator.py:neural_xc_meta_gga_eval`, Lean Theorems 6, 7).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `AllPairs-N2-NeighborList` — Evaluating all $N(N-1)/2$ atomic pairs directly in a dense matrix.
  - **`breaks_at`:** $N \ge 512$ atoms (`6.23x` excess FLOPs at $N=512$, `23.30x` at $N=2048$; Lean Theorem 1 proves $N \cdot k < N^2$ for all $N > k$).
  - **`salvage`:** Pairwise radial/angular energy kernel and minimum-image convention reuse directly inside cell-linked blocks.
  - **`closeness`:** Acceptable only for tiny isolated molecules ($N \le 64$) where box diameter $< 2 r_c$.
- **`kind`:** `counterexample`
  - **`strategy`:** `NonConservative-DirectForce-MLP` — Predicting atomic force vectors directly without differentiating a scalar potential $E$.
  - **`breaks_at`:** Any non-symmetric Jacobian yields nonzero closed-loop work (`3.203 eV` around a unit cycle) and breaks total momentum (`4.076` net force imbalance), causing NVE energy drift.
  - **`salvage`:** Feature backbone can be reused to predict scalar per-atom energies $E_i$, obtaining conservative forces via reverse-mode autodiff.
  - **`closeness`:** Usable only for damped geometry relaxation or Langevin thermostats with strong friction, never microcanonical NVE MD.
- **`kind`:** `false_step`
  - **`strategy`:** `HardCutoff-Unshifted-MLIP` — Truncating pair interactions with an indicator $r < r_c$ instead of a $C^1$ envelope.
  - **`breaks_at`:** Any pair crossing $r = r_c$ incurs a step energy jump (`1293.69` FD mismatch at $\epsilon = 10^{-4}\,\text{\AA}$ vs `3.94e-07` with smooth cosine cutoff).
  - **`salvage`:** Base Morse/radial neural basis functions remain valid once multiplied by $f_c(r) = \tfrac{1}{2}(1 + \cos(\pi r / r_c))$.
  - **`closeness`:** Never safe in MD; only tolerable for frozen single-point energy checks far from $r_c$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `CellLinked-HalfShell-MLIP` to 3-body angular (ACE / MACE) message-passing kernels with warp-level shared-memory cell caching.
- [ ] Integrate `ExactConstraint-Neural-XC` into a self-consistent Kohn-Sham grid loop for hybrid DFT/MLIP active learning.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 9.5:** `[Empirical Note — Promising]` `CellLinked-HalfShell-MLIP` matches $O(N^2)$ forces to `1.77e-16` with `2.12e-15` momentum balance and `74,565x–298,262x` FLOP reduction over $O(N^3)$ KS-DFT ($N=256$–$512$); `ExactConstraint-Neural-XC` enforces exact UEG (`0.00e+00`) and Lieb-Oxford (`<2.273`) bounds with `<1.6e-9` analytic potential parity.
- **Sec 9.5:** `[Empirical Note — Not Promising / Falsified]` Direct non-conservative force MLPs leak `3.20 eV` per closed cycle; hard-cutoff MLIPs spike to `1293.7` FD error at $r_c$; all-pairs $O(N^2)$ lists lag `23.3x` at $N=2048$.
