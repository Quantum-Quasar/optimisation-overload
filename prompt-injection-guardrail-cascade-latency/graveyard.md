# Falsification Graveyard: Rejected Naive Designs (`GuardCascade-Opt`)

All designs below are evaluated on the deterministic 20,000-query test stream (`L_fast = 1.2 ms`, `L_heavy = 45.0 ms`, 10% attack prevalence with 25% stealthy/obfuscated injections, 6% hard borderline benign prompts) against dual production SLAs: **amortized latency `< 5.0 ms`** and **end-to-end FNR `<= 1.0%`**.

---

## 1. `[NOT PROMISING]` Always-LLM-Judge (100% Stage-2 Routing)

- **Design:** Route every incoming prompt directly to the heavy LLM safety judge (`45.0 ms`) without a fast Stage-1 filter.
- **Failure Mode:** Achieves `0.00%` FNR and `0.01%` FPR, but incurs the full heavy-model latency on 100% of benign traffic (90% of the stream).
- **Exact Quantitative Failure (`breaks_at` latency SLA `< 5.0 ms`):**
  - Amortized latency = **`45.00 ms`** — misses the `< 5.0 ms` SLA by **`9.00x`** and is **`12.40x` slower** than `GuardCascade-Opt` (`3.63 ms`).

---

## 2. `[NOT PROMISING]` Fast-Classifier-Only (Stage-1 Threshold `0.50`)

- **Design:** Deploy only the `1.2 ms` DeBERTa/linear guardrail classifier with no heavy LLM escalation (`p_esc = 0%`).
- **Failure Mode:** As formalized in Lean Theorem 7 (`zero_escalation_collapses_to_fast_fnr`), zero escalation eliminates heavy-stage rescue, leaving stealthy/obfuscated prompt injections undetected.
- **Exact Quantitative Failure (`breaks_at` FNR SLA `<= 1.0%`):**
  - Amortized latency = `1.20 ms`, but end-to-end FNR = **`10.35%`** — misses the `<= 1.0%` FNR SLA by **`10.35x`** (**`29.6x` worse FNR** than `GuardCascade-Opt`'s `0.35%`).

---

## 3. `[NOT PROMISING]` Uncalibrated Fixed-Band Cascade (`[0.30, 0.70]`)

- **Design:** Escalate queries whose Stage-1 probability falls in a hand-picked symmetric uncertainty band `[0.30, 0.70]`, fast-allowing `< 0.30` and fast-blocking `> 0.70` without conformal calibration.
- **Failure Mode:** A fixed `tau_lo = 0.30` ignores the empirical tail of stealthy injections, leaking attacks into the fast-allow path; simultaneously, `tau_hi = 0.70` is overly conservative on obvious injections, wasting heavy-judge calls.
- **Exact Quantitative Failure (`breaks_at` FNR SLA `<= 1.0%`):**
  - End-to-end FNR = **`1.95%`** (misses `<= 1.0%` SLA by **`1.95x`**) at `3.35 ms` latency (`4.77%` escalation).
  - Strictly Pareto-dominated by `GuardCascade-Opt` at $\alpha = 2.0\%$, which achieves **both** lower latency (**`3.16 ms`** vs. `3.35 ms`) and **`2.05x` lower FNR** (**`0.95%`** vs. `1.95%`).

---

## 4. `[NOT PROMISING]` One-Sided Cascade (No Fast-Block, $\tau_{\text{hi}} = 1.0$)

- **Design:** Apply conformal calibration only to the lower fast-allow threshold (`tau_lo = 0.1738`), but disable fast-blocking (`tau_hi = 1.0`) so every high-confidence attack is escalated to the `45.0 ms` LLM judge.
- **Failure Mode:** Escalation rate scales directly with attack prevalence; every obvious direct injection pays `45.0 ms` unnecessarily, turning traffic spikes or DDoS-style injection waves into a latency collapse.
- **Exact Quantitative Failure (`breaks_at` all attack prevalences $\ge 5\%$):**
  - At **5% attack prevalence**: `5.66 ms` (`9.90%` esc) vs. `GuardCascade-Opt` `3.47 ms` (`5.04%` esc) — **FAILS `< 5.0 ms` SLA**.
  - At **10% attack prevalence**: `7.80 ms` (`14.66%` esc) vs. `GuardCascade-Opt` `3.65 ms` (`5.46%` esc) — **FAILS `< 5.0 ms` SLA**.
  - At **25% attack surge**: explodes to **`14.22 ms`** (`28.93%` esc, **`3.42x` slower** than `GuardCascade-Opt`'s **`4.16 ms`** at identical `0.16%` FNR).
