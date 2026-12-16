"""Lời giải Chặng 7. Chạy: python loi-giai/chang_07_dsa_v32.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_07_dsa_v32 import BAI, TEN_CHANG  # noqa: E402


def diem_indexer(q, w, K):
    return w @ np.maximum(0, q @ K.T)     # (H,) @ (H, S) -> (S,)


def chon_topk(I, t, k):
    nhin_thay = I[: t + 1]
    return np.sort(np.argsort(-nhin_thay)[:k])


def attention_thua(q, K, V, chon):
    d = K[chon] @ q / np.sqrt(q.shape[0])
    w = np.exp(d - d.max())
    return (w / w.sum()) @ V[chon]


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]]) / np.sqrt(2)
    return H


def kl(p, q):
    m = p > 0
    return np.sum(p[m] * np.log(p[m] / q[m]))


def phan_phoi_muc_tieu(A):
    tong = A.sum(axis=0)
    return tong / tong.sum()


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
