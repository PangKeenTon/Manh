"""Lời giải Chặng 12. Chạy: python loi-giai/chang_12_huan_luyen.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from _kiemtra import chay  # noqa: E402
from chang_12_huan_luyen import BAI, TEN_CHANG  # noqa: E402


def mat_mat_sft(logp, mask):
    return -np.sum(logp * mask) / np.sum(mask)


def loi_the_grpo(r, eps=1e-8):
    return (r - r.mean()) / (r.std() + eps)


def muc_tieu_cat(rho, A, eps=0.2):
    return min(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A)


def _log_softmax(z):
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def mat_mat_chung_cat(logits_thay, logits_tro):
    lp, lq = _log_softmax(logits_thay), _log_softmax(logits_tro)
    return np.sum(np.exp(lp) * (lp - lq))


def phat_do_dai(l, b, k0=1.0, b_min=25, tau=25.0, L_norm=10000, C_max=5.0):
    k = k0 * np.exp(-(b - b_min) / tau)
    return -min(C_max, k * l / L_norm)


if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG + " (lời giải)")
