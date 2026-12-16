"""Lời giải Chặng 13. Chạy: python loi-giai/chang_13_tong_hop.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_13_tong_hop import BAI, TEN_CHANG  # noqa: E402


def tham_so_chuyen_gia_kich_hoat(dim, inter, n_lop, n_chon, n_chung):
    return n_lop * (n_chon + n_chung) * 3 * dim * inter


def kv_gb(byte_moi_token, n_token):
    return byte_moi_token * n_token / 1e9


def _rmsnorm(x, g):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6) * g


def _softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _attention(x, L, n_head=2):
    T, d = x.shape
    Q, K, V = x @ L["Wq"], x @ L["Wk"], x @ L["Wv"]
    dh = d // n_head
    mat_na = np.triu(np.full((T, T), -np.inf), k=1)
    heads = []
    for h in range(n_head):
        s = slice(h * dh, (h + 1) * dh)
        heads.append(_softmax(Q[:, s] @ K[:, s].T / np.sqrt(dh) + mat_na) @ V[:, s])
    return np.concatenate(heads, axis=1) @ L["Wo"]


def _swiglu(x, w1, w3, w2):
    a = x @ w1
    return (a / (1 + np.exp(-a)) * (x @ w3)) @ w2


def _moe(u, L):
    diem = np.sqrt(np.logaddexp(0, u @ L["router"].T))      # sqrtsoftplus, (T, n_cg)
    out = np.zeros_like(u)
    for t in range(u.shape[0]):
        chon = np.argsort(-diem[t])[:2]
        w = diem[t, chon] / diem[t, chon].sum()
        out[t] = _swiglu(u[t], *L["chung"])
        for e, we in zip(chon, w):
            out[t] += we * _swiglu(u[t], *L["chuyen_gia"][e])
    return out


def mo_hinh_ti_hon(ids, P):
    x = P["E"][ids]
    X = np.stack([x, x])                                       # (2, T, d)
    for L in P["lop"]:
        h = np.einsum("i,itd->td", L["A"], X)
        a = _attention(_rmsnorm(h, L["g1"]), L)
        X = np.einsum("ij,jtd->itd", L["B"], X) + L["C"][:, None, None] * a
        h = np.einsum("i,itd->td", L["A"], X)
        m = _moe(_rmsnorm(h, L["g2"]), L)
        X = np.einsum("ij,jtd->itd", L["B"], X) + L["C"][:, None, None] * m
    return _rmsnorm(X.mean(axis=0), P["g_cuoi"]) @ P["E"].T


def sinh(ids, P, so_token):
    ids = list(ids)
    for _ in range(so_token):
        ids.append(int(np.argmax(mo_hinh_ti_hon(ids, P)[-1])))
    return ids


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
