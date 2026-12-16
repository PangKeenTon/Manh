"""Lời giải Chặng 11. Chạy: python loi-giai/chang_11_dspark_vit.py"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_11_dspark_vit import BAI, TEN_CHANG  # noqa: E402


def xac_suat_song_sot(p):
    return np.cumprod(p)


def chon_so_token_kiem_tra(p, thoi_gian):
    S = xac_suat_song_sot(p)
    hieu_qua = [(1 + S[:k].sum()) / thoi_gian(k) for k in range(len(p) + 1)]
    return int(np.argmax(hieu_qua))


def so_token_anh(cao, rong):
    gh, gw = math.ceil((cao // 14) / 3), math.ceil((rong // 14) / 3)
    return gh * (gw + 1) + 2


def cat_patch(anh, p):
    H, W, C = anh.shape
    o = anh.reshape(H // p, p, W // p, p, C).transpose(0, 2, 1, 3, 4)
    return o.reshape(-1, p * p * C)


def pixel_unshuffle(F, r):
    H, W, C = F.shape
    o = F.reshape(H // r, r, W // r, r, C).transpose(0, 2, 1, 3, 4)   # (i, j, dy, dx, C)
    return o.reshape(H // r, W // r, r * r * C)


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
