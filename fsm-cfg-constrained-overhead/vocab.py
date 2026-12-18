"""Deterministic realistic BPE vocabulary generator for V in {32K, 64K, 128K, 256K}.

Models byte-level BPE tokenizers (Llama-3 / Qwen2.5 / GPT-4o style):
- IDs 0..255: all 256 single-byte tokens (guarantees universal UTF-8 completeness).
- Structural JSON / SQL / Arithmetic multi-byte tokens (quotes, colons, braces, keywords).
- Realistic Zipf-like prefix-sharing English/code subwords (mean length ~4.1 bytes)
  so BPE prefix-trie branching and pruning reflect real production tokenizers.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple


STRUCTURAL_TOKENS: List[bytes] = [
    # JSON structural / whitespace / literals
    b'{"', b'": "', b'": ', b'":', b'", "', b'",', b'"}', b'"]', b'[{', b'}]',
    b'true', b'false', b'null', b'  ', b'    ', b'\n  ', b'\n    ', b'\n}',
    b', ', b': ', b'[]', b'{}', b'""', b'\\"', b'\\\\', b'\\n',
    # Common JSON schema keys & enum values
    b'"id"', b'"name"', b'"status"', b'"price"', b'"active"', b'"tags"',
    b'"children"', b'"meta"', b'"count"', b'"score"', b'"role"', b'"type"',
    b'"pending"', b'"closed"', b'"open"', b'"error"', b'"ok"',
    b'id', b'name', b'status', b'price', b'active', b'tags', b'children',
    b'pending', b'closed', b'open', b'user', b'admin', b'item', b'node',
    # Numeric fragments
    b'00', b'01', b'10', b'12', b'20', b'25', b'50', b'99', b'100', b'200',
    b'2025', b'2026', b'1000', b'.0', b'.5', b'.99', b'-1', b'0.', b'1.',
    # SQL & Arithmetic tokens
    b'SELECT ', b'FROM ', b'WHERE ', b'AND ', b'OR ', b'NOT ', b'IN ',
    b'SELECT', b'FROM', b'WHERE', b'AND', b'OR', b'ORDER ', b'BY ', b'LIMIT ',
    b' == ', b' != ', b' >= ', b' <= ', b' = ', b' > ', b' < ',
    b' + ', b' - ', b' * ', b' / ', b' (', b') ', b'((', b'))',
    b'users', b'orders', b'items', b'total', b'amount', b'created',
    b'amount', b'age', b'qty', b'tax', b'rate', b'sum', b'avg',
]

# Common English/code prefixes, roots, and suffixes for realistic BPE trie sharing
_PREFIXES = [
    b' ', b'  ', b'\n', b'_', b'.', b'"', b'/', b'-',
    b'th', b'he', b'in', b'er', b'an', b're', b'on', b'at', b'en', b'nd',
    b'st', b'or', b'te', b'co', b'de', b'pr', b'tr', b'ch', b'sh', b'wh',
    b'un', b'ex', b'im', b'in', b'al', b'ar', b'el', b'is', b'it', b'of',
    b'to', b'for', b'con', b'pro', b'pre', b'sub', b'inter', b'trans',
    b'get', b'set', b'add', b'del', b'run', b'val', b'str', b'int', b'num',
    b'data', b'user', b'node', b'list', b'dict', b'json', b'http', b'api',
    b'comp', b'calc', b'eval', b'init', b'load', b'save', b'read', b'send',
]

_MIDDLES = [
    b'a', b'e', b'i', b'o', b'u', b'ar', b'er', b'or', b'in', b'on', b'an',
    b'en', b'at', b'et', b'it', b'ot', b'al', b'el', b'il', b'ol', b'ul',
    b'ic', b'id', b'ig', b'im', b'ip', b'is', b'iv', b'ac', b'ad', b'ag',
    b'am', b'ap', b'as', b'av', b'ec', b'ed', b'eg', b'em', b'ep', b'es',
    b'oc', b'od', b'og', b'om', b'op', b'os', b'ov', b'uc', b'ud', b'ug',
    b'um', b'up', b'us', b'tr', b'pl', b'cl', b'gr', b'fr', b'br', b'cr',
    b'st', b'sp', b'sk', b'sm', b'sn', b'sw', b'nt', b'nd', b'ng', b'nk',
]

_SUFFIXES = [
    b'', b's', b'es', b'ed', b'ing', b'er', b'or', b'ly', b'al', b'ic',
    b'ion', b'tion', b'ment', b'ness', b'ity', b'ive', b'ous', b'ful',
    b'able', b'ible', b'ize', b'ise', b'ate', b'fy', b'ry', b'ty', b'cy',
    b'0', b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', b'9',
    b'_id', b'_name', b'_val', b'"', b',', b':', b')', b'(', b' ',
]


@dataclass
class BPEVocab:
    """Flat byte-backed vocabulary representation ready for C++20 or Python."""
    tokens: List[bytes]
    flat_bytes: bytes
    offsets: List[int]
    lengths: List[int]
    mean_len: float

    @property
    def size(self) -> int:
        return len(self.tokens)


def generate_bpe_vocab(vocab_size: int = 32768, seed: int = 42) -> BPEVocab:
    """Generate a deterministic, realistic byte-level BPE vocabulary of size V."""
    if vocab_size < 512:
        raise ValueError("vocab_size must be >= 512")

    rng = random.Random(seed)
    tokens: List[bytes] = []
    seen = set()

    # 1. All 256 single-byte tokens (0..255)
    for b in range(256):
        tok = bytes([b])
        tokens.append(tok)
        seen.add(tok)

    # 2. Structural JSON / SQL / Arithmetic tokens
    for tok in STRUCTURAL_TOKENS:
        if tok not in seen and len(tokens) < vocab_size:
            tokens.append(tok)
            seen.add(tok)

    # 3. 2-byte ASCII combinations (printable lowercase, digits, space prefixes)
    ascii_chars = b' abcdefghijklmnopqrstuvwxyz0123456789_"\':,{}[]()+-*/=<>.'
    for c1 in ascii_chars:
        for c2 in ascii_chars:
            if len(tokens) >= min(vocab_size, 2500):
                break
            tok = bytes([c1, c2])
            if tok not in seen:
                tokens.append(tok)
                seen.add(tok)
        if len(tokens) >= min(vocab_size, 2500):
            break

    # 4. Realistic prefix-sharing subwords (combinatorial prefixes + middles + suffixes)
    # Mix of 2..10 byte tokens with Zipf-like prefix reuse (critical for BPE trie fidelity)
    alpha_bytes = b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'
    n_pre = len(_PREFIXES)
    n_mid = len(_MIDDLES)
    n_suf = len(_SUFFIXES)

    attempts = 0
    while len(tokens) < vocab_size:
        attempts += 1
        r = rng.random()
        if r < 0.55:
            # prefix + middle + suffix (high trie sharing)
            p = _PREFIXES[rng.randrange(n_pre)]
            m = _MIDDLES[rng.randrange(n_mid)]
            s = _SUFFIXES[rng.randrange(n_suf)]
            tok = p + m + s
        elif r < 0.80:
            # prefix + middle + middle + suffix (longer English/code words)
            p = _PREFIXES[rng.randrange(n_pre)]
            m1 = _MIDDLES[rng.randrange(n_mid)]
            m2 = _MIDDLES[rng.randrange(n_mid)]
            s = _SUFFIXES[rng.randrange(n_suf)]
            tok = (p + m1 + m2 + s)[:12]
        elif r < 0.92:
            # Numeric / JSON / SQL mixed fragments
            kind = rng.randrange(4)
            if kind == 0:
                # digits
                dlen = rng.randint(2, 6)
                tok = bytes(rng.choice(b'0123456789') for _ in range(dlen))
            elif kind == 1:
                # quoted string fragment
                wlen = rng.randint(2, 7)
                tok = b'"' + bytes(rng.choice(b'abcdefghijklmnopqrstuvwxyz0123456789_') for _ in range(wlen))
                if rng.random() < 0.4:
                    tok += b'"'
            elif kind == 2:
                # space-prefixed identifier
                wlen = rng.randint(2, 7)
                tok = b' ' + bytes(rng.choice(b'abcdefghijklmnopqrstuvwxyz_') for _ in range(wlen))
            else:
                # operator + operand fragment
                op = rng.choice([b'+', b'-', b'*', b'/', b'=', b',', b':', b'(', b')'])
                wlen = rng.randint(1, 4)
                tok = op + bytes(rng.choice(b' abcdefghijklmnopqrstuvwxyz0123456789') for _ in range(wlen))
        else:
            # General alphanumeric / UTF-8-like fallback for large V (128K-256K)
            wlen = rng.randint(3, 8)
            tok = bytes(alpha_bytes[rng.randrange(len(alpha_bytes))] for _ in range(wlen))
            if attempts > vocab_size * 4:
                # Deterministic unique suffix to guarantee termination even at 256K
                tok = f"t{len(tokens):x}".encode("ascii")

        if tok not in seen:
            tokens.append(tok)
            seen.add(tok)

    # Pack into flat buffer
    offsets: List[int] = []
    lengths: List[int] = []
    chunks = bytearray()
    for tok in tokens:
        offsets.append(len(chunks))
        lengths.append(len(tok))
        chunks.extend(tok)

    mean_len = len(chunks) / len(tokens)
    return BPEVocab(
        tokens=tokens,
        flat_bytes=bytes(chunks),
        offsets=offsets,
        lengths=lengths,
        mean_len=mean_len,
    )


def encode_greedy(vocab: BPEVocab, text: bytes) -> List[int]:
    """Deterministic longest-match greedy encoder over the BPE vocab."""
    tok_to_id = {t: i for i, t in enumerate(vocab.tokens)}
    max_len = max(vocab.lengths)
    ids: List[int] = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for L in range(min(max_len, n - i), 0, -1):
            sub = text[i : i + L]
            tid = tok_to_id.get(sub)
            if tid is not None:
                ids.append(tid)
                i += L
                matched = True
                break
        if not matched:
            raise ValueError(f"Byte {text[i]} not in vocab")
    return ids
