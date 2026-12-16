"""Lời giải Chặng 2. Chạy: python loi-giai/chang_02_mang_no_ron.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_02_mang_no_ron import BAI, TEN_CHANG  # noqa: E402


def dem_tham_so(kich_thuoc):
    return sum(a * b + b for a, b in zip(kich_thuoc[:-1], kich_thuoc[1:]))


def mlp_xuoi(x, W1, b1, W2, b2):
    return np.maximum(0, x @ W1 + b1) @ W2 + b2


def cross_entropy(logits, dap_an):
    z = logits - np.max(logits)
    return -(z[dap_an] - np.log(np.sum(np.exp(z))))


def buoc_gd(w, b, x, y, lr):
    sai = w * x + b - y
    return w - lr * np.mean(2 * sai * x), b - lr * np.mean(2 * sai)


def buoc_adam(theta, g, m, v, t, lr=0.1, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g**2
    m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
    return theta - lr * m_hat / (np.sqrt(v_hat) + eps), m, v


def lan_truyen_nguoc(x, y, W1, W2):
    N = x.shape[0]
    z = x @ W1
    h = np.maximum(0, z)
    out = h @ W2
    d_out = (out - y) / N            # dL/d_out
    dW2 = h.T @ d_out
    d_h = d_out @ W2.T
    d_z = d_h * (z > 0)              # ReLU cho gradient đi qua khi z > 0
    dW1 = x.T @ d_z
    return dW1, dW2


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
