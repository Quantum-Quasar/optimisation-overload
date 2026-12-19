# Graveyard: Rejected & Failed Speculative Agent Tool Designs

Every entry below was evaluated deterministically in `sim.py` (`500` traces per workflow, `seed=42`, latency valuation `0.004 cents/ms`) and rejected with exact quantitative failure modes.

---

### 1. `[NOT PROMISING]` Unguarded Speculation (Speculating Side-Effecting Writes)
- **Idea:** Speculate every predicted tool call (both reads and writes such as `send_customer_email`, `issue_refund_write`, `git_push_branch`, `trigger_prod_deploy`) whenever confidence exceeds `p*` to maximize parallel overlap.
- **Why it failed:** By Theorem 3, any mispredicted non-idempotent write triggers an irreversible external side effect or expensive compensation/rollback workflow (`rollback_cost` + `rollback_latency`), which both destroys safety guarantees and actually makes net latency *worse* than `SpecTool-IdempGate`!
- **Quantitative failure mode (`sim.py`, 500 traces):**
  - **Research-QA (8-step):** **36.8%** of traces suffer write violations (`184` violations), `12.88c` rollback cost, net economic cost `39.01c` (vs `25.83c` for `SpecTool-IdempGate`).
  - **Enterprise-Ops (10-step):** **72.6%** of traces suffer write violations (`556` violations), `101.76c` rollback cost, net economic cost `132.96c` (**4.37x** worse than `SpecTool-IdempGate`'s `30.46c`, and *slower* at `6228.2ms` vs `6081.2ms`).
  - **Code-CI-Agent (12-step):** **66.2%** of traces suffer write violations (`464` violations), `139.40c` rollback cost, net economic cost `179.63c` (**4.76x** worse than `SpecTool-IdempGate`'s `37.75c`).

---

### 2. `[NOT PROMISING]` Always-Speculate Read-Only (Ignoring Break-Even Threshold `p*`)
- **Idea:** Enforce the idempotency gate (0 write violations), but blindly speculate *every* read-only tool call without checking `p >= p* = C_miss / (V_lat + C_miss)`.
- **Why it failed:** Expensive, low-confidence read-only tools (e.g., `deep_crawl_expensive` at `2.80c` / `p=0.35`, `warehouse_sql_heavy` at `4.50c` / `p=0.32`, `cloud_sandbox_fuzz` at `5.20c` / `p=0.25`) have `p* ∈ [0.61, 0.73] >> p`. Speculating them burns massive API budget on `65%–75%` miss rates for minimal marginal latency reduction.
- **Quantitative failure mode (`sim.py`, 500 traces):**
  - **Research-QA (8-step):** Wasted API cost jumps **28.4x** (`4.26c` vs `0.15c`), raising net cost from `25.83c` to `28.92c`.
  - **Enterprise-Ops (10-step):** Wasted API cost jumps **19.3x** (`3.08c` vs `0.16c`), raising net cost from `30.46c` to `32.74c`.
  - **Code-CI-Agent (12-step):** Wasted API cost explodes **173x** (`6.92c` vs `0.04c`), erasing nearly 100% of the economic gain (`43.77c` vs `43.92c` Sequential and `37.75c` `SpecTool-IdempGate`).

---

### 3. `[NOT PROMISING]` Over-Conservative Static Confidence Gate (`p >= 0.95`)
- **Idea:** Use a hard-coded static threshold `p >= 0.95` on read-only calls to avoid calibrating per-tool API cost and latency valuation `p*`.
- **Why it failed:** Real agent tool-call predictors typically achieve `0.78–0.92` calibrated confidence on standard read-only calls (`web_search`, `crm_get_account`, `repo_grep`), where cheap API costs (`0.04c–0.35c`) put the true break-even threshold at `p* ∈ [0.04, 0.25]`. A static `0.95` gate rejects every single safe high-ROI speculative call.
- **Quantitative failure mode (`sim.py`, 500 traces):**
  - **All 3 workflows:** `0.0%` latency reduction (`1.00x` speedup — identical to Sequential Execution), forfeiting `18.2%–21.5%` free critical-path latency reduction and `14.1%–16.0%` net cost savings.

---

### 4. `[NOT PROMISING]` Pure Sequential Execution (Zero Speculation)
- **Idea:** Never overlap tool execution with LLM reasoning; wait for full token generation before dispatching any tool call.
- **Why it failed:** Leaves `min(t_llm, t_tool)` of critical-path latency unexploited on every high-confidence, cheap, idempotent read step (Theorem 4–6), inflating end-to-end interactive latency and KV-cache residency cost.
- **Quantitative failure mode (`sim.py`, 500 traces):**
  - **Research-QA:** `5900.0ms` (`+27.3%` slower than `SpecTool-IdempGate`'s `4633.3ms`), net cost `30.75c` vs `25.83c`.
  - **Enterprise-Ops:** `7430.0ms` (`+22.2%` slower than `6081.2ms`), net cost `35.69c` vs `30.46c`.
  - **Code-CI-Agent:** `8510.0ms` (`+22.3%` slower than `6959.2ms`), net cost `43.92c` vs `37.75c`.
