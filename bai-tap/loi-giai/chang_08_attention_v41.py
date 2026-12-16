"""Lời giải Chặng 8. Chạy: python loi-giai/chang_08_attention_v41.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_08_attention_v41 import BAI, TEN_CHANG  # noqa: E402


def nen_kv(kv, score, m):
    n = kv.shape[0] // m
    kv = kv[: n * m].reshape(n, m, -1)
    score = score[: n * m].reshape(n, m, -1)
    w = np.exp(score - score.max(axis=1, keepdims=True))
    w = w / w.sum(axis=1, keepdims=True)        # softmax theo m token, riêng từng kênh
    return (w * kv).sum(axis=1)


def cua_so_truot(t, n_win):
    return list(range(max(0, t - n_win + 1), t + 1))


def chon_ung_vien(I, kich_thuoc_khoi, so_khoi):
    diem_khoi = I.reshape(-1, kich_thuoc_khoi).max(axis=1)
    khoi = np.sort(np.argsort(-diem_khoi)[:so_khoi])
    return (khoi[:, None] * kich_thuoc_khoi + np.arange(kich_thuoc_khoi)).ravel()


def attention_csa2(q, kv_swa, kv_nen, chon):
    kv = np.concatenate([kv_swa, kv_nen[chon]])
    d = kv @ q / np.sqrt(q.shape[0])
    w = np.exp(d - d.max())
    return (w / w.sum()) @ kv


def byte_fp4(n, khoi, byte_scale=1):
    return n // 2 + (n // khoi) * byte_scale


def byte_moi_token(ty_le_cac_lop_full):
    moi_muc = byte_fp4(512, 16) + byte_fp4(128, 32)     # 288 + 68 = 356
    return sum(moi_muc / r for r in ty_le_cac_lop_full)


def tong_vi_tri_cham_diem(cac_lop, N, kich_thuoc_pool=16384):
    tong = 0
    for che_do, ty_le in cac_lop:
        if che_do == "Full":
            tong += N // ty_le
        elif che_do == "Reindex":
            tong += min(N // ty_le, kich_thuoc_pool)
    return tong


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
