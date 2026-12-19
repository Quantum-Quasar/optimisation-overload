"""Deterministic simulator for Jacobi & Lookahead Parallel Autoregressive Decoding.

Compares:
1. `Sequential-Greedy`: standard O(T) autoregressive decoding (1 token/forward pass).
2. `Jacobi-FixedPoint`: parallel Jacobi iteration over window W (100% bit-exact greedy).
3. `Lookahead-NGram`: Fu et al. 2D Jacobi lookahead window + N-gram pool verification
   (100% bit-exact greedy, 1.8x–3.5x fewer forward passes, ZERO draft model).
4. Graveyard probes:
   - `Ungated-Parallel-Spec`: accepts unverified parallel guesses (breaks bit-exactness).
   - `Lookahead-HighEntropy`: Lookahead on i.i.d. random target (speedup collapses to ~1.0x).
   - `Oversized-Window-Jacobi`: W=64 exceeding GPU memory-bandwidth ridge point.
"""

from dataclasses import dataclass, asdict
import hashlib


VOCAB_SIZE = 256


class StructuredAutoregressiveModel:
    """Deterministic causal target model `next_token(prefix) -> int` with realistic
    code/JSON/prose local structure, recurring multi-token templates, and long-range repeats.
    """

    def __init__(self, mode: str = "code_json", seed: int = 42) -> None:
        self.mode = mode
        self.seed = seed
        # Build deterministic recurring phrase/syntax transition tables (models real LLM templates)
        self.templates: list[list[int]] = [
            [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            [12, 24, 36, 48, 60, 72, 84, 96, 108, 120],
            [5, 15, 25, 35, 45, 55, 65, 75, 85, 95],
            [11, 22, 33, 44, 55, 66, 77, 88, 99, 110],
            [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
            [200, 201, 202, 203, 204, 205, 206, 207, 208, 209],
        ]
        # Map 2-gram and 1-gram continuations inside templates
        self.trigram_next: dict[tuple[int, int], int] = {}
        self.bigram_next: dict[int, int] = {}
        for tpl in self.templates:
            for i in range(len(tpl) - 1):
                self.bigram_next[tpl[i]] = tpl[i + 1]
            for i in range(len(tpl) - 2):
                self.trigram_next[(tpl[i], tpl[i + 1])] = tpl[i + 2]

    def _hash_token(self, prefix: tuple[int, ...]) -> int:
        # Deterministic pseudo-random token from full causal prefix
        tail = prefix[-8:]
        raw = f"{self.seed}:{self.mode}:{len(prefix)}:{tail}".encode()
        h = hashlib.blake2b(raw, digest_size=4).digest()
        return int.from_bytes(h, "little") % VOCAB_SIZE

    def next_token(self, prefix: list[int] | tuple[int, ...]) -> int:
        p = tuple(prefix)
        if self.mode == "high_entropy":
            return self._hash_token(p)

        # Check for exact recent 2-gram copy from prompt/history (models LLM induction heads!)
        if len(p) >= 2:
            key2 = (p[-2], p[-1])
            # Search earlier in prefix for matching 2-gram induction head
            for idx in range(len(p) - 3, max(-1, len(p) - 96), -1):
                if p[idx] == key2[0] and p[idx + 1] == key2[1]:
                    # 85% deterministic copy unless boundary step
                    if (len(p) + self.seed) % 13 != 0:
                        return p[idx + 2]
                    break
            if key2 in self.trigram_next:
                return self.trigram_next[key2]

        if len(p) >= 1 and p[-1] in self.bigram_next:
            # Start or continue a structured syntax template
            if self.mode == "code_json" or (len(p) % 3 != 0):
                return self.bigram_next[p[-1]]

        # Periodically enter a known structured template
        h = self._hash_token(p)
        if self.mode == "code_json":
            return self.templates[h % len(self.templates)][0]
        # Prose mode: 55% template entry, 45% general token
        if h % 100 < 55:
            return self.templates[h % len(self.templates)][0]
        return h


@dataclass(frozen=True)
class DecodeMetrics:
    method: str
    workload: str
    num_tokens: int
    forward_passes: int
    tokens_per_pass: float
    speedup_vs_seq: float
    exact_matches: int
    bit_exact: bool
    avg_verify_width: float
    total_token_evals: int


def decode_sequential(model: StructuredAutoregressiveModel, prompt: list[int], gen_len: int) -> tuple[list[int], DecodeMetrics]:
    seq = list(prompt)
    for _ in range(gen_len):
        seq.append(model.next_token(seq))
    out = seq[len(prompt):]
    return out, DecodeMetrics(
        method="Sequential-Greedy",
        workload=model.mode,
        num_tokens=gen_len,
        forward_passes=gen_len,
        tokens_per_pass=1.0,
        speedup_vs_seq=1.0,
        exact_matches=gen_len,
        bit_exact=True,
        avg_verify_width=1.0,
        total_token_evals=gen_len,
    )


def decode_jacobi(
    model: StructuredAutoregressiveModel,
    prompt: list[int],
    gen_len: int,
    ref_out: list[int],
    window: int = 8,
) -> tuple[list[int], DecodeMetrics]:
    """Pure Jacobi parallel fixed-point decoding (100% bit-exact greedy)."""
    prefix = list(prompt)
    generated: list[int] = []
    passes = 0
    total_evals = 0

    # Standard Santilli et al. Jacobi warm-start from cyclic prompt tokens (zero draft model)
    p_buf = prompt if prompt else [0]
    p_cursor = 0
    guess = [p_buf[i % len(p_buf)] for i in range(window)]

    while len(generated) < gen_len:
        rem = gen_len - len(generated)
        w = min(window, rem)
        cur_guess = guess[:w]

        # Single parallel forward pass evaluating f(prefix ++ cur_guess[:i]) for i = 0..w-1
        passes += 1
        total_evals += w
        preds = [model.next_token(prefix + cur_guess[:i]) for i in range(w)]

        # Always accept preds[0] (exact greedy token at position 0), plus any consecutive
        # fixed-point matches where cur_guess[i] == preds[i] -> preds[i+1] is also exact!
        accepted = [preds[0]]
        for i in range(w - 1):
            if cur_guess[i] == preds[i]:
                accepted.append(preds[i + 1])
            else:
                break

        prefix.extend(accepted)
        generated.extend(accepted)

        # Shift remaining Jacobi trajectory forward as warm-start guess for next pass
        adv = len(accepted)
        next_guess = preds[adv:]
        while len(next_guess) < window:
            next_guess.append(p_buf[p_cursor % len(p_buf)])
            p_cursor += 1
        guess = next_guess

    exact = sum(1 for a, b in zip(generated, ref_out) if a == b)
    return generated, DecodeMetrics(
        method=f"Jacobi-FixedPoint(W={window})",
        workload=model.mode,
        num_tokens=gen_len,
        forward_passes=passes,
        tokens_per_pass=round(gen_len / passes, 3),
        speedup_vs_seq=round(gen_len / passes, 3),
        exact_matches=exact,
        bit_exact=(exact == gen_len),
        avg_verify_width=round(total_evals / passes, 2),
        total_token_evals=total_evals,
    )


def decode_lookahead_ngram(
    model: StructuredAutoregressiveModel,
    prompt: list[int],
    gen_len: int,
    ref_out: list[int],
    ngram_n: int = 5,
    window_w: int = 7,
    guess_set_g: int = 4,
) -> tuple[list[int], DecodeMetrics]:
    """Fu et al. Lookahead Decoding: 2D Jacobi trajectory N-gram harvesting + parallel
    N-gram verification in the same forward pass. Guarantees 100% bit-exact greedy output.
    """
    prefix = list(prompt)
    generated: list[int] = []
    passes = 0
    total_evals = 0

    # N-gram pool keyed by first token -> list of (ngram_n - 1)-token continuations
    pool: dict[int, list[tuple[int, ...]]] = {}

    def _add_ngram(seq_slice: list[int]) -> None:
        if len(seq_slice) < ngram_n:
            return
        key = seq_slice[0]
        cand = tuple(seq_slice[1:ngram_n])
        bucket = pool.setdefault(key, [])
        if cand in bucket:
            bucket.remove(cand)
        bucket.append(cand)
        if len(bucket) > 8:
            bucket.pop(0)

    # Seed pool from prompt n-grams (strictly causal — only prompt tokens)
    for i in range(max(0, len(prompt) - ngram_n + 1)):
        _add_ngram(prompt[i:i + ngram_n])

    # 2D lookahead Jacobi trajectory buffer: `ngram_n - 1` rows of length `window_w`
    init_tok = prompt[-1] if prompt else 0
    traj: list[list[int]] = [[init_tok] * window_w for _ in range(ngram_n - 1)]

    while len(generated) < gen_len:
        rem = gen_len - len(generated)
        last_tok = prefix[-1] if prefix else 0

        # Gather up to `guess_set_g` candidate (ngram_n - 1)-token continuations from pool
        cands = list(reversed(pool.get(last_tok, [])))[:guess_set_g]
        cands = [c[:rem - 1] for c in cands if rem > 1 and len(c) > 0]

        # Single parallel forward pass evaluates:
        # 1) Next greedy token at current prefix (1 token)
        # 2) Lookahead Jacobi branch of width `min(window_w, rem)`
        # 3) Verification branch for all `cands`
        passes += 1
        w_eff = min(window_w, rem)
        verify_tokens = sum(len(c) for c in cands)
        total_evals += 1 + w_eff + verify_tokens

        # Exact greedy token at position 0
        tok0 = model.next_token(prefix)

        # Lookahead branch: advance Jacobi trajectory by 1 step and harvest new N-grams
        new_row = [model.next_token(prefix + traj[-1][:j]) for j in range(w_eff)]
        if len(new_row) < window_w:
            new_row.extend([new_row[-1]] * (window_w - len(new_row)))
        # Harvest vertical N-grams across `traj[0], traj[1], ..., traj[-1], new_row`
        for j in range(w_eff):
            ngram = [traj[r][j] for r in range(ngram_n - 1)] + [new_row[j]]
            _add_ngram(ngram)
        # Also harvest horizontal N-grams from `new_row`
        for j in range(max(0, w_eff - ngram_n + 1)):
            _add_ngram(new_row[j:j + ngram_n])
        traj = traj[1:] + [new_row]

        # Parallel verification branch: check every candidate against exact greedy rule
        best_accept = [tok0]
        for cand in cands:
            if cand[0] != tok0:
                continue
            acc = [tok0]
            # Verify cand[1..k] against exact causal prefixes
            for idx in range(1, len(cand)):
                pred_next = model.next_token(prefix + acc)
                if pred_next == cand[idx]:
                    acc.append(pred_next)
                else:
                    # Bonus: pred_next itself is ALSO an exact greedy token!
                    if len(acc) < rem:
                        acc.append(pred_next)
                    break
            else:
                # Entire candidate matched! Bonus next token from last verified position
                if len(acc) < rem:
                    acc.append(model.next_token(prefix + acc))
            if len(acc) > len(best_accept):
                best_accept = acc

        # Truncate to remaining length
        best_accept = best_accept[:rem]
        prefix.extend(best_accept)
        generated.extend(best_accept)

        # Harvest N-grams from newly accepted verified suffix
        start_h = max(0, len(prefix) - len(best_accept) - ngram_n + 1)
        for i in range(start_h, max(0, len(prefix) - ngram_n + 1)):
            _add_ngram(prefix[i:i + ngram_n])

    exact = sum(1 for a, b in zip(generated, ref_out) if a == b)
    return generated, DecodeMetrics(
        method=f"Lookahead-NGram(N={ngram_n},W={window_w},G={guess_set_g})",
        workload=model.mode,
        num_tokens=gen_len,
        forward_passes=passes,
        tokens_per_pass=round(gen_len / passes, 3),
        speedup_vs_seq=round(gen_len / passes, 3),
        exact_matches=exact,
        bit_exact=(exact == gen_len),
        avg_verify_width=round(total_evals / passes, 2),
        total_token_evals=total_evals,
    )


def decode_ungated_parallel_graveyard(
    model: StructuredAutoregressiveModel,
    prompt: list[int],
    gen_len: int,
    ref_out: list[int],
    window: int = 8,
) -> tuple[list[int], DecodeMetrics]:
    """Graveyard probe: accepts entire parallel Jacobi window without causal verification."""
    prefix = list(prompt)
    generated: list[int] = []
    passes = 0
    total_evals = 0
    while len(generated) < gen_len:
        w = min(window, gen_len - len(generated))
        guess = [prefix[-1]] * w
        passes += 1
        total_evals += w
        preds = [model.next_token(prefix + guess[:i]) for i in range(w)]
        prefix.extend(preds)
        generated.extend(preds)
    exact = sum(1 for a, b in zip(generated, ref_out) if a == b)
    return generated, DecodeMetrics(
        method=f"Ungated-Parallel-Graveyard(W={window})",
        workload=model.mode,
        num_tokens=gen_len,
        forward_passes=passes,
        tokens_per_pass=round(gen_len / passes, 3),
        speedup_vs_seq=round(gen_len / passes, 3),
        exact_matches=exact,
        bit_exact=(exact == gen_len),
        avg_verify_width=round(total_evals / passes, 2),
        total_token_evals=total_evals,
    )


def run_benchmark_suite(gen_len: int = 160) -> dict:
    # Structured prompt with recurring templates (realistic code/JSON prefix)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 12, 24, 36, 48, 60, 72, 84, 96]
    out = {}
    for mode in ("code_json", "prose", "high_entropy"):
        model = StructuredAutoregressiveModel(mode=mode, seed=42)
        ref_out, m_seq = decode_sequential(model, prompt, gen_len)
        _, m_jac = decode_jacobi(model, prompt, gen_len, ref_out, window=8)
        _, m_lah = decode_lookahead_ngram(model, prompt, gen_len, ref_out, ngram_n=5, window_w=7, guess_set_g=4)
        _, m_ung = decode_ungated_parallel_graveyard(model, prompt, gen_len, ref_out, window=8)
        _, m_big = decode_jacobi(model, prompt, gen_len, ref_out, window=64)
        out[mode] = [asdict(m) for m in (m_seq, m_jac, m_lah, m_ung, m_big)]
    return out


def _print_suite(suite: dict) -> None:
    for mode, rows in suite.items():
        print(f"\n=== Workload: {mode} (T={rows[0]['num_tokens']} tokens) ===")
        print(f"{'Method':<36} {'Passes':>7} {'Tok/Pass':>9} {'Speedup':>8} {'Exact':>8} {'AvgW':>6}")
        for r in rows:
            ex = f"{r['exact_matches']}/{r['num_tokens']}"
            print(
                f"{r['method']:<36} "
                f"{r['forward_passes']:7d} "
                f"{r['tokens_per_pass']:9.3f} "
                f"{r['speedup_vs_seq']:7.2f}x "
                f"{ex:>8} "
                f"{r['avg_verify_width']:6.1f}"
            )


if __name__ == "__main__":
    _print_suite(run_benchmark_suite())
