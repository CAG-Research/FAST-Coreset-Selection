from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ProcrustesTransform:
    R: np.ndarray
    s: float
    t: np.ndarray


def _pair_by_pca_axis(Y: np.ndarray, Y_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    def first_pc(Z: np.ndarray) -> np.ndarray:
        Zc = Z - Z.mean(axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
        return (Zc @ Vt[0:1].T).ravel()

    s1 = first_pc(Y)
    s2 = first_pc(Y_ref)
    i1 = np.argsort(s1)
    i2 = np.argsort(s2)
    m = min(len(i1), len(i2))
    return i1[:m], i2[:m]


def procrustes_align(Y: np.ndarray, Y_ref: np.ndarray) -> Tuple[np.ndarray, ProcrustesTransform]:
    muY = Y.mean(axis=0, keepdims=True)
    muR = Y_ref.mean(axis=0, keepdims=True)
    Yc = Y - muY
    Rc = Y_ref - muR
    if Y.shape[0] != Y_ref.shape[0]:
        idxY, idxR = _pair_by_pca_axis(Yc, Rc)
        Yp = Yc[idxY]
        Rp = Rc[idxR]
    else:
        Yp, Rp = Yc, Rc

    M = Yp.T @ Rp
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    num = np.trace((Yp @ R).T @ Rp)
    den = np.trace((Yp).T @ Yp) + 1e-12
    s = float(num / den)
    t = (muR - s * muY @ R).ravel()
    Y_aligned = s * Y @ R + t
    return Y_aligned, ProcrustesTransform(R=R, s=s, t=t)


def apply_transform(Y: np.ndarray, T: ProcrustesTransform) -> np.ndarray:
    return T.s * Y @ T.R + T.t


def farthest_point_sampling(Y: np.ndarray, n_select: int, seed: int = 0) -> np.ndarray:
    rs = np.random.RandomState(seed)
    N = Y.shape[0]
    sel = [rs.randint(0, N)]
    d2 = ((Y - Y[sel[0]]) ** 2).sum(axis=1)
    for _ in range(1, n_select):
        i = int(np.argmax(d2))
        sel.append(i)
        d2 = np.minimum(d2, ((Y - Y[i]) ** 2).sum(axis=1))
    return np.array(sel, dtype=int)

