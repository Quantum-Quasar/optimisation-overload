# Contributing to `optimisation-overload`

Welcome to `optimisation-overload` — an empirical AI compute optimization research repository pairing runnable kernels, simulators, and mathematical proofs with structured knowledge ledgers and a falsification graveyard.

Every contribution must be **reproducible, falsifiable, and verification-contracted**. Claims without runnable verification code are not accepted.

---

## 1. Repository Architecture

To support parallel research tracks without merge conflicts, the repository uses a four-layer knowledge protocol (see `knowledge/SCHEMA.md`):

1. **Problem Lab Directory (`<problem-slug>/`)**
   - Self-contained implementation, benchmarks, proofs (optional `PROOFS.md`), unit/parity tests, `verify.py`, `claim.json`, and `README.md`.
2. **Per-Lab Knowledge Ledger (`knowledge/ledgers/<problem-slug>.md`)**
   - Synthesizes all tested pathways with `[PROMISING]`, `[MIXED]`, or `[NOT PROMISING]` verdicts, reusable **Verified Primitives**, and **Structured Graveyard / Failure Reports**.
3. **Cross-Problem Composition & Verification (`knowledge/COMPOSITION.md`, `cross-problem-verifier/`, `verifier-wave-*/`)**
   - Documents multiplicative optimization stacks and destructive resource-collision guardrails (`C1–C13+`).
4. **Coordinator-Merged Registries (`knowledge/INDEX.md`, `knowledge/BOARD.md`, `docs/AI Compute Optimization Audit.md`)**
   - Merged centrally after each wave or pull request is verified. **Do not edit these shared registry files directly** in a lab PR unless you are running a coordinator merge.

---

## 2. Ways to Contribute

- **Add a New Research Lab:** Pick an open topic from `knowledge/BOARD.md` or `docs/AI Compute Optimization Audit.md` and build a new `<problem-slug>/` lab testing both strong baselines and candidate optimizations.
- **Run a Loop-2 Deep-Dive:** Extend an existing lab with compiled C++/SIMD/Triton microkernels, tighter theoretical bounds, hardware roofline calibration, or stress tests that probe its `breaks_at` boundary.
- **Falsify an Existing Claim:** Submit a counterexample, regime inversion, or hardware-wall test showing where a `[PROMISING]` method breaks down, and log it in the lab's graveyard.
- **Invent Research-Grade Novel Algorithms & Methods:** Beyond systems/kernel engineering, we actively encourage first-principles algorithmic breakthroughs — new mathematical formulations, tighter certified bounds, novel hybrid operators, variance-reduced/quantized optimization schemes, or asymptotic complexity reductions. Every novel method must include:
  - A formal derivation or proof sketch (in `PROOFS.md` or `README.md`) of why it beats SOTA baselines and its exact operating regime.
  - Head-to-head empirical parity & stress testing against the strongest published baseline (proving both where the novel method wins and its exact `breaks_at` boundary).
  - Reusable verified primitives documented in `knowledge/ledgers/<problem-slug>.md` so downstream labs can compose with it.
- **Machine-Checked Lean 4 Proofs of Efficiency & Correctness (`proofs.lean`):** Whenever a lab proves an exact complexity bound, optimality condition, crossover inequality, exactness/invariance identity, or stability/contraction theorem, contributors and agents are strongly encouraged to formalize it in **Lean 4** (`<problem-slug>/proofs.lean`) with **zero `sorry` and zero custom axioms**, verified directly via `lean <problem-slug>/proofs.lean` (and optionally invoked from `verify.py` when `lean` is available on `PATH`). Pure Lean 4 core (`Init`) proofs compile in seconds without external network dependencies; Mathlib proofs are welcome when pre-cached in a local Lake environment.
- **Add Composition & Collision Tests:** Prove whether two verified optimizations compose multiplicatively or collide on shared hardware resources (HBM bandwidth, registers/SMEM, L1d, WAN RTT, or numerical dynamic range).

---

## 3. Required Files for Every Lab

Every `<problem-slug>/` contribution must include:

| File | Requirement |
| :--- | :--- |
| `<problem-slug>/README.md` | Problem statement, baselines, test matrix, headline quantitative results, and exact reproduction commands. |
| `<problem-slug>/verify.py` | Deterministic, self-contained verification entrypoint (`python3 <problem-slug>/verify.py`) that exits `0` on `PASS`, runs in `<30s` on CPU, and checks all key claims and parity gates. |
| `<problem-slug>/claim.json` | Machine-readable verification contract (canonical schema below) so independent verifiers can re-run and audit your lab automatically. |
| `<problem-slug>/tests/` (or `test_*.py`) | Unit and numerical-parity tests runnable via `pytest`. |
| `knowledge/ledgers/<problem-slug>.md` | Structured ledger following `knowledge/SCHEMA.md` verbatim. |

### Canonical `claim.json` Schema

Use this canonical v1 schema so independent verifier sweeps validate your lab with zero schema drift:

```json
{
  "schema_version": "1.0",
  "lab": "<problem-slug>",
  "audit_section": "Sec X.Y",
  "verify_command": "python3 <problem-slug>/verify.py",
  "exactness_contract": "Exact FP64 parity (<1e-13) / 0 integer mismatches / TVD = 0 (or specify approximation tolerance)",
  "claims": [
    {
      "id": "C1",
      "pathway": "Short pathway name",
      "verdict": "PROMISING | MIXED | NOT_PROMISING",
      "metric": "Exact quantitative result and baseline comparison",
      "regime": "Hardware, batch size, sequence length, or distribution regime"
    }
  ]
}
```

---

## 4. Scientific & Falsification Standards

1. **Always Beat a Strong Baseline:** Never compare only against a naive or unoptimized implementation. Include the strongest standard baseline (e.g., FP64 exact reference, BLAS3/AVX-512 SIMD, FlashAttention/GQA, cosine AdamW, or standard DP).
2. **State Exactness Explicitly:** Distinguish bit-exact / mathematically exact methods (`0` mismatches, `TVD = 0`, `<1e-12` FP64 parity) from approximate/lossy ones, and quantify approximation error under adversarial distributions (e.g., $\pm 12\sigma$ outliers, Zipfian skew, high coherence, long-context needle-in-a-haystack).
3. **Log Every Dead End in the Graveyard:** Non-promising results are first-class research outputs. Every `[NOT PROMISING]` pathway in `knowledge/ledgers/<problem-slug>.md` must include five fields:
   - **`kind`**: `counterexample | false_step | gap | known_barrier | hardware_wall | regime_inversion | overhead_exceeds_gain | other`
   - **`strategy`**: The approach and core idea tested.
   - **`breaks_at`**: The exact mathematical, numerical, or hardware threshold where it fails (concrete numbers, never vague).
   - **`salvage`**: What remains true and reusable (lemmas, kernels, sub-components).
   - **`closeness`**: Narrow regimes where it still works, or the exact assumption/hardware change needed to revive it.
4. **Deterministic Seeds:** Fix all PRNG seeds in benchmarks, Monte Carlo checks, and `verify.py` so results are reproducible across machines.

---

## 5. Hygiene & Pre-Submission Checklist

Before opening a pull request or committing:

- [ ] **No compiled binaries or build artifacts:** Never commit ELF executables, `.so`/`.o` files, `__pycache__/`, or `.pytest_cache/`. If your lab uses C++/Cython, commit source code + `.gitignore` and compile on the fly inside `verify.py` (cleaning up or ignoring binaries).
- [ ] **Scope boundary respected:** Changes touch only `<problem-slug>/` and `knowledge/ledgers/<problem-slug>.md` (do not edit `knowledge/INDEX.md`, `knowledge/BOARD.md`, or `docs/AI Compute Optimization Audit.md` in a single-lab PR).
- [ ] **Lean 4 proofs checked (if `proofs.lean` is present):** `lean <problem-slug>/proofs.lean` exits `0` with zero `sorry`.
- [ ] **Verification passes cleanly:**
  ```bash
  python3 <problem-slug>/verify.py
  pytest <problem-slug>/
  ```
- [ ] **No stray binaries check:**
  ```bash
  find <problem-slug> -type f -exec file {} + | grep -iE "ELF|shared object"
  ```
  *(Must return empty.)*
- [ ] **Ledger format verified:** Contains `## Pathway Verdict Summary` (`| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |`), `## Reusable Verified Primitives`, and `## Structured Graveyard / Failure Reports`.

---

## 6. Pull Request & Commit Workflow

1. Fork or branch from `main`:
   ```bash
   git checkout -b lab/<problem-slug>
   ```
2. Implement your lab, unit tests, `verify.py`, `claim.json`, and `knowledge/ledgers/<problem-slug>.md`.
3. Run your verification suite and confirm `0` failures and `0` stray binaries.
4. Commit with a concise, descriptive message:
   ```bash
   git commit -m "lab(<problem-slug>): add <short summary> + verified ledger"
   ```
5. Open a pull request against `main` including the stdout summary of `python3 <problem-slug>/verify.py`. Maintainers/coordinators will run the independent verifier sweep and merge your ledger into `knowledge/INDEX.md`, `knowledge/BOARD.md`, `knowledge/COMPOSITION.md`, and `docs/AI Compute Optimization Audit.md`.
