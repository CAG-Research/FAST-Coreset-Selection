from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _row_norms(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.sqrt((X * X).sum(axis=1, keepdims=True) + eps)


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    return X / _row_norms(X)


def rescale01_sparse(A: sp.csr_matrix) -> sp.csr_matrix:
    A = A.tocsr(copy=True)
    if A.nnz == 0:
        return A
    vmax = A.data.max()
    if vmax > 0:
        A.data /= vmax
    return A


def _cls_name(c) -> str:
    s = str(c)
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in s)


def _wrap_to_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi


def _safe_mean(x: np.ndarray, axis: int = 0) -> np.ndarray:
    if x.size == 0:
        return np.zeros((x.shape[1] if axis == 0 else x.shape[0]), dtype=x.dtype)
    return x.mean(axis=axis)

