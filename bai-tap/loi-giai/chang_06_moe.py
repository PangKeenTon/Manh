"""Lời giải Chặng 6. Chạy: python loi-giai/chang_06_moe.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_06_moe import BAI, TEN_CHANG  # noqa: E402


def sqrtsoftplus(z):
    return np.sqrt(np.logaddexp(0, z))   # ln(1 + e^z) viết ổn định


def dinh_tuyen(diem, bias, k, route_scale=1.0):
    chi_so = np.argsort(-(diem + bias))[:k]
    trong_so = diem[chi_so] / diem[chi_so].sum()
    return chi_so, trong_so * route_scale


def moe_mot_token(x, cac_chuyen_gia, chuyen_gia_chung, chi_so, trong_so):
    out = chuyen_gia_chung(x)
    for i, w in zip(chi_so, trong_so):
        out = out + w * cac_chuyen_gia[i](x)
    return out


def cap_nhat_bias(bias, tai, u=0.001):
    return bias + u * np.sign(tai.mean() - tai)


def dinh_tuyen_theo_nhom(diem, n_nhom, n_giu, k):
    nhom = diem.reshape(n_nhom, -1)
    diem_nhom = np.sort(nhom, axis=1)[:, -2:].sum(axis=1)
    giu = np.argsort(-diem_nhom)[:n_giu]
    che = np.full_like(nhom, -np.inf)
    che[giu] = nhom[giu]
    return set(np.argsort(-che.ravel())[:k].tolist())


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
