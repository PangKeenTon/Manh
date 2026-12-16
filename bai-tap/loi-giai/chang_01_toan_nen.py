"""Lời giải Chặng 1. Chạy: python loi-giai/chang_01_toan_nen.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_01_toan_nen import BAI, TEN_CHANG  # noqa: E402


def tich_vo_huong(a, b):
    tong = 0
    for x, y in zip(a, b):
        tong += x * y
    return tong


def cosine(a, b):
    return tich_vo_huong(a, b) / (tich_vo_huong(a, a) ** 0.5 * tich_vo_huong(b, b) ** 0.5)


def nhan_ma_tran_vector(W, x):
    return [tich_vo_huong(hang, x) for hang in W]


def softmax(z):
    e = np.exp(z - np.max(z))  # trừ max: số lớn nhất thành 0, exp(0) = 1, không tràn
    return e / e.sum()


def relu(x):
    return np.maximum(0, x)


def silu(x):
    return x / (1 + np.exp(-x))


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
