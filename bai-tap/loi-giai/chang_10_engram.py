"""Lời giải Chặng 10. Chạy: python loi-giai/chang_10_engram.py"""
import os
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_10_engram import BAI, TEN_CHANG  # noqa: E402


def chuan_hoa_token(s):
    s = s.strip().lower().replace("đ", "d")
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


def trich_ngram(ids, n, pad=0):
    dem = [pad] * (n - 1) + list(ids)
    return [tuple(dem[t + n - 1 - k] for k in range(n)) for t in range(len(ids))]


def bam_ngram(ids, n, he_so, cac_mod, pad=0):
    ket_qua = []
    for ng in trich_ngram(ids, n, pad):
        mix = 0
        for x, m in zip(ng, he_so):
            mix ^= x * m
        ket_qua.append([mix % mod for mod in cac_mod])
    return np.array(ket_qua, dtype=np.int64)


def _la_so_nguyen_to(x):
    if x < 2:
        return False
    i = 2
    while i * i <= x:
        if x % i == 0:
            return False
        i += 1
    return True


def so_nguyen_to_tiep(bat_dau, da_dung):
    x = bat_dau + 1
    while not (_la_so_nguyen_to(x) and x not in da_dung):
        x += 1
    return x


def cong_ngu_canh(k, h):
    def rms(v):
        return v / np.sqrt(np.mean(v**2) + 1e-6)

    s = rms(k) @ rms(h) / np.sqrt(len(h))
    return 1 / (1 + np.exp(-np.sign(s) * np.sqrt(abs(s))))


def tra_bang(cac_bang, chi_so):
    return np.concatenate([bang[chi_so[:, k]] for k, bang in enumerate(cac_bang)], axis=1)


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
