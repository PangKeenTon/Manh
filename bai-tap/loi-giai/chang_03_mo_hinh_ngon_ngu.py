"""Lời giải Chặng 3. Chạy: python loi-giai/chang_03_mo_hinh_ngon_ngu.py"""
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_03_mo_hinh_ngon_ngu import BAI, TEN_CHANG  # noqa: E402


def bpe_mot_buoc(tokens):
    dem = Counter(zip(tokens[:-1], tokens[1:]))
    nhieu_nhat = max(dem.values())
    # cặp nhiều nhất, nếu hòa thì cặp xuất hiện đầu tiên
    cap = next(c for c in zip(tokens[:-1], tokens[1:]) if dem[c] == nhieu_nhat)
    moi, i = [], 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == cap:
            moi.append(tokens[i] + tokens[i + 1])
            i += 2
        else:
            moi.append(tokens[i])
            i += 1
    return cap, moi


def embedding_bang_one_hot(E, ids):
    one_hot = np.zeros((len(ids), E.shape[0]))
    one_hot[np.arange(len(ids)), ids] = 1
    return one_hot @ E


def hoc_bigram(cac_cau):
    dem = defaultdict(Counter)
    for cau in cac_cau:
        for a, b in zip(cau[:-1], cau[1:]):
            dem[a][b] += 1
    return {a: {b: n / sum(c.values()) for b, n in c.items()} for a, c in dem.items()}


def ap_temperature(logits, T):
    z = logits / T
    e = np.exp(z - z.max())
    return e / e.sum()


def top_p(probs, p):
    thu_tu = np.argsort(-probs)
    tong_don = np.cumsum(probs[thu_tu])
    so_giu = np.searchsorted(tong_don, p - 1e-12) + 1   # số phần tử nhỏ nhất có tổng ≥ p
    out = np.zeros_like(probs)
    giu = thu_tu[:so_giu]
    out[giu] = probs[giu]
    return out / out.sum()


def sinh_tham_lam(P, bat_dau, so_token):
    cau = [bat_dau]
    for _ in range(so_token):
        if cau[-1] not in P:
            break
        cau.append(max(P[cau[-1]], key=P[cau[-1]].get))
    return cau


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
