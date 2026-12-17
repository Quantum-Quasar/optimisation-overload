"""Python ctypes bindings for libtcq.so (bitshift TCQ, Viterbi, E8 lattice, FWHT)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "libtcq.so"
_lib = ctypes.CDLL(str(_LIB_PATH))

_c_float_p = ctypes.POINTER(ctypes.c_float)
_c_uint16_p = ctypes.POINTER(ctypes.c_uint16)
_c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

_lib.tcq_get_edge_codebook.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_float, _c_float_p
]
_lib.tcq_get_edge_codebook.restype = None

_lib.tcq_viterbi_encode_batch.argtypes = [
    _c_float_p, _c_float_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_uint32, ctypes.c_float,
    _c_uint16_p, _c_uint8_p, _c_float_p,
]
_lib.tcq_viterbi_encode_batch.restype = None

_lib.tcq_decode_lookup_free.argtypes = [
    _c_uint16_p, _c_uint8_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_uint32, ctypes.c_float,
    _c_float_p,
]
_lib.tcq_decode_lookup_free.restype = None

_lib.e8_quantize_batch.argtypes = [
    _c_float_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, _c_float_p
]
_lib.e8_quantize_batch.restype = None

_lib.fwht_batch.argtypes = [_c_float_p, ctypes.c_int, ctypes.c_int]
_lib.fwht_batch.restype = None

MODE_3INST = 0
MODE_CUBIC = 1
MODE_LUT_GAUSS = 2

MODE_NAMES = {
    MODE_3INST: "3INST (Irwin-Hall n=4, lookup-free)",
    MODE_CUBIC: "CUBIC (Irwin-Hall + cubic tail, lookup-free)",
    MODE_LUT_GAUSS: "LUT_GAUSS (exact Phi^-1 Gaussian hash)",
}


def get_edge_codebook(L: int, K: int, mode: int = MODE_3INST, seed: int = 0, scale: float = 1.0) -> np.ndarray:
    num_edges = 1 << (L + K)
    out = np.empty(num_edges, dtype=np.float32)
    _lib.tcq_get_edge_codebook(L, K, mode, seed, np.float32(scale), out.ctypes.data_as(_c_float_p))
    return out


def viterbi_encode(
    weights: np.ndarray,
    L: int,
    K: int,
    mode: int = MODE_3INST,
    seed: int = 0,
    scale: float = 1.0,
    hess_diag: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode 2D array [B, T] (or 1D [T]) with exact Viterbi bitshift TCQ.

    Returns:
        init_states: uint16 [B]
        symbols:     uint8  [B, T] (each in [0, 2^K - 1])
        recon:       float32 [B, T]
    """
    was_1d = weights.ndim == 1
    w = np.ascontiguousarray(weights[None, :] if was_1d else weights, dtype=np.float32)
    B, T = w.shape
    h_ptr = _c_float_p()  # NULL
    h_arr = None
    if hess_diag is not None:
        h_arr = np.ascontiguousarray(hess_diag[None, :] if was_1d else hess_diag, dtype=np.float32)
        if h_arr.shape != w.shape:
            raise ValueError(f"hess_diag shape {h_arr.shape} != weights shape {w.shape}")
        h_ptr = h_arr.ctypes.data_as(_c_float_p)

    init_states = np.empty(B, dtype=np.uint16)
    symbols = np.empty((B, T), dtype=np.uint8)
    recon = np.empty((B, T), dtype=np.float32)

    _lib.tcq_viterbi_encode_batch(
        w.ctypes.data_as(_c_float_p),
        h_ptr,
        B, T, L, K, mode,
        ctypes.c_uint32(seed),
        ctypes.c_float(scale),
        init_states.ctypes.data_as(_c_uint16_p),
        symbols.ctypes.data_as(_c_uint8_p),
        recon.ctypes.data_as(_c_float_p),
    )
    if was_1d:
        return init_states[0:1], symbols[0], recon[0]
    return init_states, symbols, recon


def decode_lookup_free(
    init_states: np.ndarray,
    symbols: np.ndarray,
    L: int,
    K: int,
    mode: int = MODE_3INST,
    seed: int = 0,
    scale: float = 1.0,
) -> np.ndarray:
    """Decode [B, T] symbols via lookup-free bitshift register computation."""
    was_1d = symbols.ndim == 1
    sym = np.ascontiguousarray(symbols[None, :] if was_1d else symbols, dtype=np.uint8)
    ist = np.ascontiguousarray(init_states, dtype=np.uint16)
    B, T = sym.shape
    recon = np.empty((B, T), dtype=np.float32)
    _lib.tcq_decode_lookup_free(
        ist.ctypes.data_as(_c_uint16_p),
        sym.ctypes.data_as(_c_uint8_p),
        B, T, L, K, mode,
        ctypes.c_uint32(seed),
        ctypes.c_float(scale),
        recon.ctypes.data_as(_c_float_p),
    )
    return recon[0] if was_1d else recon


def e8_quantize(x: np.ndarray, scale: float, max_norm2: float = 0.0) -> np.ndarray:
    """Quantize array (length multiple of 8) to nearest E8 lattice points."""
    orig_shape = x.shape
    flat = np.ascontiguousarray(x.reshape(-1), dtype=np.float32)
    if flat.size % 8 != 0:
        raise ValueError(f"E8 requires total elements divisible by 8, got {flat.size}")
    n_vecs = flat.size // 8
    out = np.empty_like(flat)
    _lib.e8_quantize_batch(
        flat.ctypes.data_as(_c_float_p),
        n_vecs,
        ctypes.c_float(scale),
        ctypes.c_float(max_norm2),
        out.ctypes.data_as(_c_float_p),
    )
    return out.reshape(orig_shape)


def fwht(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last axis (power of 2)."""
    arr = np.array(x, dtype=np.float32, copy=True, order="C")
    n = arr.shape[-1]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dim, got {n}")
    B = arr.size // n
    _lib.fwht_batch(arr.ctypes.data_as(_c_float_p), B, n)
    return arr
