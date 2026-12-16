"""
Chặng 12 · Huấn luyện mô hình lớn: bài tập code
===============================================
Bài đọc liên quan: kien-thuc/sft.md, hoc-tang-cuong.md, chung-cat.md, reasoning-effort.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_12_huan_luyen.py
Lời giải: loi-giai/chang_12_huan_luyen.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 12 · Huấn luyện mô hình lớn"


# Bài 1. Mất mát SFT: chỉ tính trên token của trợ lý (mask = 1), bỏ qua token của người dùng (mask = 0).
#   L = - tổng(logp * mask) / tổng(mask)
def mat_mat_sft(logp, mask):
    raise NotImplementedError


# Bài 2. Lợi thế (advantage) của GRPO: A = (r - trung_bình(r)) / (độ_lệch_chuẩn(r) + eps)
def loi_the_grpo(r, eps=1e-8):
    raise NotImplementedError


# Bài 3. Mục tiêu "cắt" (clip) của PPO/GRPO cho một token:
#   min( rho * A,  clip(rho, 1 - eps, 1 + eps) * A ),   rho = pi_moi / pi_cu
def muc_tieu_cat(rho, A, eps=0.2):
    raise NotImplementedError


# Bài 4. Chưng cất: KL(P_thầy || P_trò), với P = softmax(logits).
def mat_mat_chung_cat(logits_thay, logits_tro):
    raise NotImplementedError


# Bài 5. Phạt độ dài theo mức nỗ lực b (công thức 9–10 của bài báo V4.1):
#   k(b) = k0 * exp(-(b - b_min) / tau);   phạt = -min(C_max, k(b) * l / L_norm)
def phat_do_dai(l, b, k0=1.0, b_min=25, tau=25.0, L_norm=10000, C_max=5.0):
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["mat_mat_sft"]
    logp = np.log(np.array([0.1, 0.5, 0.25, 0.9]))
    assert np.isclose(f(logp, np.array([0, 1, 1, 0])), -(np.log(0.5) + np.log(0.25)) / 2), "chỉ lấy token có mask = 1"


def _t2(ns):
    f = ns["loi_the_grpo"]
    assert np.allclose(f(np.array([1.0, 0, 1, 0])), [1, -1, 1, -1], atol=1e-6), "ví dụ trong hoc-tang-cuong.md"
    assert np.allclose(f(np.array([1.0, 1, 1, 1])), 0), "cả nhóm đúng hết: lợi thế = 0, không học gì"


def _t3(ns):
    f = ns["muc_tieu_cat"]
    assert np.isclose(f(1.5, 2.0), 2.4), "A > 0 và rho vượt 1.2: bị cắt ở 1.2 * 2"
    assert np.isclose(f(1.1, 2.0), 2.2), "rho trong khoảng cho phép: không cắt"
    assert np.isclose(f(0.5, -1.0), -0.8), "A < 0: lấy min nên dùng 0.8 * (-1) = -0.8"
    assert np.isclose(f(1.5, -1.0), -1.5), "A < 0 và rho lớn: KHÔNG được cắt (min chọn -1.5), để phạt hết mức"


def _t4(ns):
    f = ns["mat_mat_chung_cat"]
    z = np.array([2.0, 1.0, 0.1])
    assert np.isclose(f(z, z), 0, atol=1e-12), "trò giống hệt thầy thì mất mát = 0"
    assert np.isclose(f(z, z + 7), 0, atol=1e-12), "cộng cùng một số vào logits không đổi phân phối"
    assert f(z, z[::-1]) > 0.5


def _t5(ns):
    f = ns["phat_do_dai"]
    assert np.isclose(f(20000, 50), -2 * np.exp(-1), atol=1e-4), "bảng trong reasoning-effort.md: b = 50 → -0.74"
    assert np.isclose(f(20000, 100), -2 * np.exp(-3), atol=1e-4), "b = 100 → -0.10"
    assert np.isclose(f(10**6, 25), -5.0), "phạt không vượt quá C_max"


BAI = [
    ("Bài 1: mất mát SFT có mask", _t1),
    ("Bài 2: lợi thế GRPO", _t2),
    ("Bài 3: mục tiêu cắt PPO/GRPO", _t3),
    ("Bài 4: mất mát chưng cất", _t4),
    ("Bài 5: phạt độ dài theo nỗ lực", _t5),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
