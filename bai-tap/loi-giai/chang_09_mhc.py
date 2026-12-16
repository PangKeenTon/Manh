"""Lời giải Chặng 9. Chạy: python loi-giai/chang_09_mhc.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_09_mhc import BAI, TEN_CHANG  # noqa: E402


def sinkhorn(M, so_vong=20):
    P = np.exp(M - M.max())
    for _ in range(so_vong):
        P = P / P.sum(axis=1, keepdims=True)
        P = P / P.sum(axis=0, keepdims=True)
    return P


def buoc_mhc(X, A, B, C, F):
    return B @ X + C[:, None] * F(A @ X)


def chay_nhieu_lop(X, cac_B):
    ket_qua = []
    for B in cac_B:
        X = B @ X
        ket_qua.append(np.abs(X).max())
    return ket_qua


def newton_schulz(G, so_buoc=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / np.linalg.norm(G)
    for _ in range(so_buoc):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X


def chinh_rms(U, muc_tieu=0.18):
    return U * muc_tieu / np.sqrt(np.mean(U**2))


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
