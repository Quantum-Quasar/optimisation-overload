"""Runnable Byte-Level BPE and SuperBPE (cross-whitespace superword merges)
implementations, plus production-scale vocabulary HBM / FLOPs accounting
and character/arithmetic/code-boundary probes.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

# GPT-4 / Llama-3 style simplified pre-tokenization regex (never merges across whitespace)
_PRETOKEN_RE = re.compile(
    rb"""[ ]?[A-Za-z]+|[ ]?[0-9]+|[ ]?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def pretokenize_bytes(data: bytes) -> List[bytes]:
    """Split bytes into whitespace-bounded pre-tokens (standard BPE stage)."""
    return _PRETOKEN_RE.findall(data)


@dataclass
class TokenizationStats:
    name: str
    domain: str
    num_bytes: int
    num_tokens: int
    num_words: int
    bytes_per_token: float
    fertility_tokens_per_word: float
    cross_whitespace_tokens: int
    cross_whitespace_frac: float
    lossless_roundtrip: bool


class ByteLevelBPE:
    """Exact byte-level BPE tokenizer with optional SuperBPE Stage-2
    cross-whitespace superword merges.

    - Standard BPE: `superbpe_transition_frac = 1.0` (all merges respect pre-token boundaries).
    - SuperBPE (Liu et al., 2025): Stage 1 trains `int(num_merges * t)` merges within
      pre-token boundaries; Stage 2 drops whitespace pre-tokenization and trains the
      remaining merges across full sequences to learn multi-word superwords.
    """

    def __init__(self, name: str = "BPE", superbpe_transition_frac: float = 1.0):
        assert 0.0 < superbpe_transition_frac <= 1.0
        self.name = name
        self.superbpe_transition_frac = superbpe_transition_frac
        self.merges: List[Tuple[int, int]] = []
        self.merge_rank: Dict[Tuple[int, int], int] = {}
        self.stage1_merges: int = 0
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def _apply_merge_to_seq(seq: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        out: List[int] = []
        i = 0
        n = len(seq)
        a, b = pair
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(seq[i])
                i += 1
        return out

    def train(self, corpus: bytes, target_vocab_size: int = 2048) -> None:
        """Train BPE or two-stage SuperBPE deterministically on raw bytes."""
        assert target_vocab_size >= 256
        num_merges = target_vocab_size - 256
        self.stage1_merges = int(round(num_merges * self.superbpe_transition_frac))
        self.merges = []
        self.merge_rank = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        # Stage 1: pre-tokenized word-frequency table (fast & exact)
        pretokens = pretokenize_bytes(corpus)
        word_counts: Dict[Tuple[int, ...], int] = Counter(
            tuple(pt) for pt in pretokens if len(pt) > 0
        )

        next_id = 256
        for _ in range(self.stage1_merges):
            pair_counts: Counter[Tuple[int, int]] = Counter()
            for word, freq in word_counts.items():
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq
            if not pair_counts:
                break
            best_pair = min(pair_counts.keys(), key=lambda p: (-pair_counts[p], p))
            if pair_counts[best_pair] < 2:
                break
            self.merges.append(best_pair)
            self.merge_rank[best_pair] = len(self.merges) - 1
            self.vocab[next_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            new_word_counts: Dict[Tuple[int, ...], int] = {}
            for word, freq in word_counts.items():
                if len(word) >= 2:
                    merged = tuple(self._apply_merge_to_seq(list(word), best_pair, next_id))
                else:
                    merged = word
                new_word_counts[merged] = new_word_counts.get(merged, 0) + freq
            word_counts = new_word_counts
            next_id += 1

        # Stage 2 (SuperBPE only): drop whitespace pre-tokenization, keep line chunks
        stage2_merges = num_merges - len(self.merges)
        if stage2_merges > 0 and self.superbpe_transition_frac < 1.0:
            lines = corpus.splitlines(keepends=True)
            seqs: List[List[int]] = []
            for line in lines:
                seq: List[int] = []
                for pt in pretokenize_bytes(line):
                    seq.extend(self._encode_chunk(pt, max_rank=self.stage1_merges))
                if seq:
                    seqs.append(seq)

            for _ in range(stage2_merges):
                pair_counts = Counter()
                for seq in seqs:
                    for i in range(len(seq) - 1):
                        pair_counts[(seq[i], seq[i + 1])] += 1
                if not pair_counts:
                    break
                best_pair = min(pair_counts.keys(), key=lambda p: (-pair_counts[p], p))
                if pair_counts[best_pair] < 2:
                    break
                self.merges.append(best_pair)
                self.merge_rank[best_pair] = len(self.merges) - 1
                self.vocab[next_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
                seqs = [self._apply_merge_to_seq(seq, best_pair, next_id) for seq in seqs]
                next_id += 1

    def _encode_chunk(self, chunk: bytes, max_rank: int | None = None) -> List[int]:
        ids = list(chunk)
        if len(ids) < 2:
            return ids
        limit = len(self.merges) if max_rank is None else max_rank
        while len(ids) >= 2:
            best_rank = limit
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_rank.get(pair, limit)
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = self._apply_merge_to_seq(ids, best_pair, 256 + best_rank)
        return ids

    def encode(self, data: bytes) -> List[int]:
        """Encode bytes into token IDs (Stage 1 pre-tokenized, then Stage 2 if SuperBPE)."""
        if not data:
            return []
        if self.superbpe_transition_frac >= 1.0 or len(self.merges) <= self.stage1_merges:
            out: List[int] = []
            for pt in pretokenize_bytes(data):
                out.extend(self._encode_chunk(pt))
            return out

        out = []
        for line in data.splitlines(keepends=True):
            ids: List[int] = []
            for pt in pretokenize_bytes(line):
                ids.extend(self._encode_chunk(pt, max_rank=self.stage1_merges))
            while len(ids) >= 2:
                best_rank = len(self.merges)
                best_pair = None
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    rank = self.merge_rank.get(pair, len(self.merges))
                    if self.stage1_merges <= rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                ids = self._apply_merge_to_seq(ids, best_pair, 256 + best_rank)
            out.extend(ids)
        return out

    def decode(self, ids: Sequence[int]) -> bytes:
        return b"".join(self.vocab[i] for i in ids)

    def evaluate_domain(self, domain: str, data: bytes) -> TokenizationStats:
        ids = self.encode(data)
        decoded = self.decode(ids)
        lossless = decoded == data
        words = data.decode("utf-8", errors="replace").split()
        num_words = max(1, len(words))
        cross_ws = 0
        for tid in ids:
            tok_bytes = self.vocab[tid]
            stripped = tok_bytes.strip()
            if stripped and any(b in stripped for b in (32, 9, 10)):
                cross_ws += 1
        num_toks = max(1, len(ids))
        return TokenizationStats(
            name=self.name,
            domain=domain,
            num_bytes=len(data),
            num_tokens=len(ids),
            num_words=num_words,
            bytes_per_token=len(data) / num_toks,
            fertility_tokens_per_word=len(ids) / num_words,
            cross_whitespace_tokens=cross_ws,
            cross_whitespace_frac=cross_ws / num_toks,
            lossless_roundtrip=lossless,
        )


def evaluate_probes(
    tokenizer: ByteLevelBPE, probes: Dict[str, List]
) -> Dict[str, float]:
    """Measure character-boundary alignment, arithmetic digit consistency,
    and code edit-boundary disruption rate."""
    # 1. Spelling / character-level probe:
    # Fraction of bytes represented as single-byte tokens (direct character visibility).
    char_visibility_scores = []
    for word in probes["spelling_probes"]:
        raw = word.encode("utf-8")
        ids = tokenizer.encode(raw)
        single_byte_chars = sum(1 for tid in ids if len(tokenizer.vocab[tid]) == 1)
        char_visibility_scores.append(single_byte_chars / len(raw))

    # 2. Arithmetic digit-splitting probe:
    # - digit_exact_alignment_acc: fraction of multi-digit numbers tokenized as 1 digit/token
    # - digit_op_contamination_rate: fraction of numbers where a token merges digits with
    #   non-space operators/symbols or trailing whitespace (SuperBPE cross-boundary merge).
    digit_clean_count = 0
    digit_op_contam_count = 0
    total_numbers = 0
    for expr in probes["arithmetic_probes"]:
        raw = expr.encode("utf-8")
        ids = tokenizer.encode(raw)
        pos = 0
        tok_spans = []
        for tid in ids:
            tb = tokenizer.vocab[tid]
            tok_spans.append((pos, pos + len(tb), tb))
            pos += len(tb)

        for m in re.finditer(rb"[0-9]+", raw):
            total_numbers += 1
            s, e = m.start(), m.end()
            overlapping = [tb for (ts, te, tb) in tok_spans if ts < e and te > s]
            # Strip a single leading space (standard GPT/Llama pretoken convention) before checking contamination
            contaminated = any(
                not (tb[1:] if tb.startswith(b" ") else tb).isdigit()
                for tb in overlapping
            )
            if contaminated:
                digit_op_contam_count += 1
            if all(len(tb) == 1 and tb.isdigit() for tb in overlapping):
                digit_clean_count += 1

    # 3. Code edit-boundary probe:
    # Given (before, after) editing a single identifier/literal, check whether the
    # unchanged prefix up to the *pre-token* boundary before the edit (allowing a leading
    # space on the edited word) keeps identical token IDs (KV-prefix cache preservation).
    preserved_prefix_count = 0
    total_edits = len(probes["code_edit_probes"])
    for before, after in probes["code_edit_probes"]:
        b_bytes = before.encode("utf-8")
        a_bytes = after.encode("utf-8")
        diff_idx = 0
        while diff_idx < min(len(b_bytes), len(a_bytes)) and b_bytes[diff_idx] == a_bytes[diff_idx]:
            diff_idx += 1
        # Back up over a single leading space if present so we test the word boundary before the edit
        boundary_idx = diff_idx - 1 if (diff_idx > 0 and b_bytes[diff_idx - 1] == 32) else diff_idx

        b_ids = tokenizer.encode(b_bytes)
        a_ids = tokenizer.encode(a_bytes)
        b_pos = 0
        aligned = False
        for k, tid in enumerate(b_ids):
            b_pos += len(tokenizer.vocab[tid])
            if b_pos in (boundary_idx, diff_idx):
                if k < len(a_ids) and a_ids[: k + 1] == b_ids[: k + 1]:
                    aligned = True
                break
        if aligned:
            preserved_prefix_count += 1

    return {
        "char_visibility_acc": sum(char_visibility_scores) / max(1, len(char_visibility_scores)),
        "digit_exact_alignment_acc": digit_clean_count / max(1, total_numbers),
        "digit_op_contamination_rate": digit_op_contam_count / max(1, total_numbers),
        "code_edit_prefix_preserved_rate": preserved_prefix_count / max(1, total_edits),
    }


def vocab_overhead_analysis(
    vocab_sizes: Sequence[int] = (32768, 128256, 256000, 512000),
) -> List[Dict[str, float]]:
    """Compute exact BF16 embedding + untied LM-head parameter/HBM overhead and
    per-token LM-head FLOP fraction across 1B, 3B, 8B, and 70B Llama-3-style models.
    """
    models = {
        "1B": {"L": 16, "d": 2048, "d_ff": 8192, "n_h": 32, "n_kv": 8, "d_h": 64},
        "3B": {"L": 28, "d": 3072, "d_ff": 8192, "n_h": 24, "n_kv": 8, "d_h": 128},
        "8B": {"L": 32, "d": 4096, "d_ff": 14336, "n_h": 32, "n_kv": 8, "d_h": 128},
        "70B": {"L": 80, "d": 8192, "d_ff": 28672, "n_h": 64, "n_kv": 8, "d_h": 128},
    }
    rows: List[Dict[str, float]] = []
    for mname, cfg in models.items():
        L, d, d_ff = cfg["L"], cfg["d"], cfg["d_ff"]
        d_kv = cfg["n_kv"] * cfg["d_h"]
        backbone_params = L * (2 * d * d + 2 * d * d_kv + 3 * d * d_ff)
        backbone_flops_per_tok = 2 * backbone_params

        for V in vocab_sizes:
            vocab_params_untied = 2 * V * d
            lm_head_flops_per_tok = 2 * d * V
            vocab_hbm_gb_bf16 = (vocab_params_untied * 2) / (1024**3)
            backbone_hbm_gb_bf16 = (backbone_params * 2) / (1024**3)
            vocab_param_share = vocab_params_untied / (backbone_params + vocab_params_untied)
            lm_flop_share = lm_head_flops_per_tok / (backbone_flops_per_tok + lm_head_flops_per_tok)
            rows.append({
                "model": mname,
                "vocab_size": float(V),
                "backbone_params_b": backbone_params / 1e9,
                "vocab_params_b": vocab_params_untied / 1e9,
                "backbone_hbm_gb": backbone_hbm_gb_bf16,
                "vocab_hbm_gb": vocab_hbm_gb_bf16,
                "vocab_param_share_pct": 100.0 * vocab_param_share,
                "lm_head_flop_share_pct": 100.0 * lm_flop_share,
            })
    return rows
