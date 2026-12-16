"""Lời giải Chặng 4. Chạy: python loi-giai/chang_04_transformer.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_04_transformer import BAI, TEN_CHANG, softmax  # noqa: E402


def attention(Q, K, V, nhan_qua=True):
    diem = Q @ K.T / np.sqrt(Q.shape[-1])
    if nhan_qua:
        T = Q.shape[0]
        diem = diem + np.triu(np.full((T, T), -np.inf), k=1)  # j > i: -vô cùng
    return softmax(diem) @ V


def multi_head_attention(X, Wq, Wk, Wv, Wo, n_head):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    dh = X.shape[1] // n_head
    cac_head = [attention(Q[:, h * dh:(h + 1) * dh], K[:, h * dh:(h + 1) * dh], V[:, h * dh:(h + 1) * dh])
                for h in range(n_head)]
    return np.concatenate(cac_head, axis=1) @ Wo


def rmsnorm(x, g, eps=1e-6):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps) * g


def swiglu_ffn(x, w1, w3, w2):
    a = x @ w1
    return (a / (1 + np.exp(-a)) * (x @ w3)) @ w2


def rope(x, pos, base=10000.0):
    d = x.shape[0]
    theta = base ** (-np.arange(0, d, 2) / d)       # theta_i = base^(-2i/d)
    goc = pos * theta
    a, b = x[0::2], x[1::2]
    out = np.empty_like(x, dtype=float)
    out[0::2] = a * np.cos(goc) - b * np.sin(goc)
    out[1::2] = a * np.sin(goc) + b * np.cos(goc)
    return out


def khoi_transformer(X, p, n_head):
    X = X + multi_head_attention(rmsnorm(X, p["g1"]), p["Wq"], p["Wk"], p["Wv"], p["Wo"], n_head)
    return X + swiglu_ffn(rmsnorm(X, p["g2"]), p["w1"], p["w3"], p["w2"])


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
