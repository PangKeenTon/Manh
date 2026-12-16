"""
Chặng 6 · Mixture of Experts: bài tập code
==========================================
Bài đọc liên quan: kien-thuc/moe.md, can-bang-tai.md
(và hoc-deepseek-v32/kien-thuc/dinh-tuyen-theo-nhom.md cho bài 5)

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_06_moe.py
Lời giải: loi-giai/chang_06_moe.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 6 · Mixture of Experts"


# Bài 1. Hàm điểm của V4.1: sqrtsoftplus(z) = sqrt(ln(1 + e^z))
def sqrtsoftplus(z):
    raise NotImplementedError


# Bài 2. Bộ định tuyến kiểu DeepSeek (Gate trong model.py):
#   - CHỌN k chuyên gia theo (diem + bias)
#   - nhưng TRỌNG SỐ lấy từ diem gốc (không có bias), chuẩn hóa tổng = 1, rồi nhân route_scale
def dinh_tuyen(diem, bias, k, route_scale=1.0):
    """diem, bias: (E,). Trả về (chi_so (k,), trong_so (k,)), chi_so sắp theo điểm (diem+bias) giảm dần."""
    raise NotImplementedError


# Bài 3. Lớp MoE cho một token: đầu ra = chuyên gia chung(x) + tổng trong_so[i] * chuyen_gia[chi_so[i]](x)
def moe_mot_token(x, cac_chuyen_gia, chuyen_gia_chung, chi_so, trong_so):
    """cac_chuyen_gia: list hàm f(x). chuyen_gia_chung: một hàm f(x)."""
    raise NotImplementedError


# Bài 4. Cân bằng tải không cần hàm mất mát phụ: b_i ← b_i + u * sign(c̄ - c_i)
def cap_nhat_bias(bias, tai, u=0.001):
    """tai: (E,) số token mỗi chuyên gia nhận được trong bước vừa rồi."""
    raise NotImplementedError


# Bài 5. Định tuyến giới hạn theo nhóm của V3/V3.2:
#   chia E chuyên gia thành n_nhom nhóm liên tiếp; điểm nhóm = TỔNG 2 điểm cao nhất trong nhóm;
#   giữ n_giu nhóm có điểm nhóm cao nhất; chỉ chọn top-k chuyên gia trong các nhóm được giữ.
def dinh_tuyen_theo_nhom(diem, n_nhom, n_giu, k):
    """Trả về tập (set) chỉ số chuyên gia được chọn."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["sqrtsoftplus"]
    assert np.isclose(f(np.array(0.0)), np.sqrt(np.log(2))), "sqrtsoftplus(0) = sqrt(ln 2) ≈ 0.833"
    z = np.array([-30.0, 30.0])
    assert np.all(f(z) >= 0) and np.isclose(f(z)[1], np.sqrt(30), rtol=1e-6), "z lớn thì softplus(z) ≈ z"


def _t2(ns):
    f = ns["dinh_tuyen"]
    diem = np.array([0.2, 0.9, 0.7, 0.5])
    bias = np.array([0.0, 0.0, -0.5, 0.0])
    cs, ts = f(diem, bias, 2, route_scale=1.5)
    assert list(cs) == [1, 3], f"chuyên gia 2 bị bias âm đẩy ra; phải chọn [1, 3], bạn chọn {list(cs)}"
    assert np.allclose(ts, np.array([0.9, 0.5]) / 1.4 * 1.5), "trọng số lấy từ điểm GỐC (0.9, 0.5), chuẩn hóa rồi nhân 1.5"


def _t3(ns):
    f = ns["moe_mot_token"]
    cg = [lambda x, a=a: a * x for a in (1.0, 2.0, 3.0)]
    out = f(np.array([1.0, 1.0]), cg, lambda x: -x, np.array([2, 0]), np.array([0.5, 0.25]))
    assert np.allclose(out, [0.75, 0.75]), "-x + 0.5*3x + 0.25*1x = 0.75x"


def _t4(ns):
    f = ns["cap_nhat_bias"]
    b = f(np.zeros(4), np.array([500, 100, 300, 300]))
    assert np.allclose(b, [-0.001, 0.001, 0, 0]), "ví dụ trong can-bang-tai.md"
    rng = np.random.default_rng(0)
    so_thich = np.array([3.0, 0.0, 0.0, 0.0])   # mọi token đều "thích" chuyên gia 0
    bias = np.zeros(4)
    for _ in range(3000):
        diem = so_thich + rng.normal(size=(64, 4))
        chon = np.argmax(diem + bias, axis=1)
        bias = f(bias, np.bincount(chon, minlength=4), u=0.01)
    tai = np.bincount(np.argmax(so_thich + rng.normal(size=(4000, 4)) + bias, axis=1), minlength=4) / 4000
    assert tai.max() < 0.35, f"sau 3000 bước, tải phải gần đều (≈0.25 mỗi chuyên gia), bạn ra {tai}"


def _t5(ns):
    f = ns["dinh_tuyen_theo_nhom"]
    diem = np.array([0.9, 0.1, 0.1, 0.1,   0.5, 0.5, 0.0, 0.0,   0.6, 0.6, 0.6, 0.6,   0.0, 0.0, 0.0, 0.95])
    chon = f(diem, n_nhom=4, n_giu=2, k=3)
    # điểm nhóm: [1.0, 1.0, 1.2, 0.95] → giữ nhóm 2 và (nhóm 0 hoặc 1, hòa) ...
    assert 15 not in chon, "chuyên gia 15 điểm cao (0.95) nhưng nhóm 3 bị loại, nên không được chọn"
    assert len(chon) == 3 and {8, 9, 10, 11} & chon, f"phải chọn 3 chuyên gia trong các nhóm được giữ, bạn ra {chon}"
    diem2 = np.array([0.9, 0.0, 0.0, 0.0,   0.5, 0.45, 0.0, 0.0,   0.1, 0.1, 0.1, 0.1,   0.0, 0.0, 0.0, 0.0])
    assert f(diem2, n_nhom=4, n_giu=1, k=2) == {4, 5}, "nhóm 1 (0.5+0.45=0.95) thắng nhóm 0 (0.9+0=0.9) vì tính TỔNG 2 điểm cao nhất"


BAI = [
    ("Bài 1: sqrtsoftplus", _t1),
    ("Bài 2: bộ định tuyến", _t2),
    ("Bài 3: lớp MoE", _t3),
    ("Bài 4: cân bằng tải bằng bias", _t4),
    ("Bài 5: định tuyến theo nhóm (V3.2)", _t5),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
