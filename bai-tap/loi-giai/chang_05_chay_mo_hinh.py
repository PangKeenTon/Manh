"""Lời giải Chặng 5. Chạy: python loi-giai/chang_05_chay_mo_hinh.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_05_chay_mo_hinh import BAI, LUOI_E2M1, TEN_CHANG  # noqa: E402


def kv_byte_moi_token(n_lop, n_kv_head, head_dim, byte_moi_so):
    return 2 * n_lop * n_kv_head * head_dim * byte_moi_so


class KVCache:
    def __init__(self):
        self.K = []
        self.V = []

    def buoc(self, q, k, v):
        self.K.append(k)
        self.V.append(v)
        K, V = np.array(self.K), np.array(self.V)
        d = K @ q / np.sqrt(q.shape[0])
        w = np.exp(d - d.max())
        return (w / w.sum()) @ V


def attention_theo_khoi(q, K, V, khoi):
    m, l, o = -np.inf, 0.0, np.zeros(V.shape[1])
    for i in range(0, K.shape[0], khoi):
        d = K[i:i + khoi] @ q / np.sqrt(q.shape[0])
        m_moi = max(m, d.max())
        he_so = np.exp(m - m_moi)          # nhân lại phần đã cộng dồn theo max mới
        w = np.exp(d - m_moi)
        l = l * he_so + w.sum()
        o = o * he_so + w @ V[i:i + khoi]
        m = m_moi
    return o / l


def luong_tu_int8(x):
    s = np.max(np.abs(x)) / 127
    return np.round(x / s).astype(np.int8), s


def luong_tu_fp4(x):
    s = np.max(np.abs(x)) / 6
    y = np.abs(x) / s
    gan_nhat = LUOI_E2M1[np.argmin(np.abs(y[:, None] - LUOI_E2M1[None, :]), axis=1)]
    return np.sign(x) * gan_nhat * s


def xac_minh_nhap(nhap, lon):
    ket_qua = []
    for i, t in enumerate(nhap):
        if t != lon[i]:
            return ket_qua + [lon[i]]
        ket_qua.append(t)
    return ket_qua + [lon[len(nhap)]]


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
