"""
Chặng 9 · mHC: nhiều luồng residual: bài tập code
=================================================
Bài đọc liên quan: kien-thuc/sinkhorn.md, mhc.md, muon.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_09_mhc.py
Lời giải: loi-giai/chang_09_mhc.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 9 · mHC, Sinkhorn và Muon"


# Bài 1. Sinkhorn: từ ma trận M bất kỳ, lấy P = exp(M), rồi lặp `so_vong` lần:
# chia mỗi hàng cho tổng hàng, rồi chia mỗi cột cho tổng cột. Kết quả gần "ngẫu nhiên kép".
def sinkhorn(M, so_vong=20):
    raise NotImplementedError


# Bài 2. Một bước mHC (công thức 2): X_moi = B @ X + C[:, None] * F(A @ X)
def buoc_mhc(X, A, B, C, F):
    """X: (n, d) n luồng; A: (n,) trộn thành 1 đầu vào; B: (n, n); C: (n,); F: hàm (d,) -> (d,)."""
    raise NotImplementedError


# Bài 3. Chạy X qua nhiều lớp chỉ gồm phép trộn residual: X ← B_l @ X.
# Trả về list độ lớn lớn nhất max|X| sau mỗi lớp, để so sánh B ngẫu nhiên kép với B tùy ý.
def chay_nhieu_lop(X, cac_B):
    raise NotImplementedError


# Bài 4. Trực giao hóa Newton–Schulz của Muon (muon.md). Với G (m, n):
#   X = G / ||G||_F ; lặp 5 lần: A = X @ X.T ; B = b*A + c*A@A ; X = a*X + B@X
# với (a, b, c) = (3.4445, -4.7750, 2.0315). Mọi giá trị kỳ dị của kết quả nằm gần 1.
def newton_schulz(G, so_buoc=5):
    raise NotImplementedError


# Bài 5. Đưa RMS của ma trận cập nhật về mục tiêu (V4.1 dùng 0,18): U * muc_tieu / RMS(U),
# với RMS(U) = sqrt(trung bình U^2).
def chinh_rms(U, muc_tieu=0.18):
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["sinkhorn"]
    P = f(np.random.default_rng(0).normal(size=(4, 4)) * 2)
    assert np.all(P >= 0), "mọi phần tử phải ≥ 0"
    assert np.allclose(P.sum(axis=0), 1, atol=1e-6) and np.allclose(P.sum(axis=1), 1, atol=1e-3), "tổng mỗi hàng và mỗi cột phải ≈ 1"


def _t2(ns):
    f = ns["buoc_mhc"]
    X = np.array([[1.0, 0.0], [3.0, 2.0]])
    A = np.array([0.5, 0.5])
    B = np.array([[0.0, 1.0], [1.0, 0.0]])
    C = np.array([1.0, 2.0])
    out = f(X, A, B, C, lambda h: 10 * h)
    # A@X = [2, 1] → F = [20, 10]; B@X đổi chỗ 2 luồng
    assert np.allclose(out, [[23.0, 12.0], [41.0, 20.0]]), f"phải ra [[23,12],[41,20]], bạn ra {out}"


def _t3(ns):
    f, sk = ns["chay_nhieu_lop"], ns["sinkhorn"]
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, 16))
    B_kep = [sk(rng.normal(size=(4, 4)) * 2, 50) for _ in range(60)]
    B_tuy_y = [np.eye(4) + 0.3 * rng.normal(size=(4, 4)) for _ in range(60)]
    m_kep, m_tuy_y = f(X, B_kep), f(X, B_tuy_y)
    assert len(m_kep) == 60, "phải trả về 60 giá trị, mỗi lớp một"
    assert max(m_kep) <= np.abs(X).max() + 1e-6, "B ngẫu nhiên kép là phép trung bình: max|X| không bao giờ tăng"
    assert m_tuy_y[-1] > 100 * np.abs(X).max(), "B tùy ý: tín hiệu bùng nổ sau 60 lớp"


def _t4(ns):
    f = ns["newton_schulz"]
    G = np.random.default_rng(2).normal(size=(16, 32))
    s = np.linalg.svd(f(G), compute_uv=False)
    assert s.shape == (16,), "kết quả phải cùng kích thước với G"
    assert s.min() > 0.6 and s.max() < 1.25, f"giá trị kỳ dị phải nằm quanh 1 (khoảng 0.7 đến 1.2), bạn ra [{s.min():.2f}, {s.max():.2f}]"


def _t5(ns):
    f = ns["chinh_rms"]
    U = np.random.default_rng(3).normal(size=(8, 8)) * 7
    assert np.isclose(np.sqrt(np.mean(f(U) ** 2)), 0.18), "RMS sau khi chỉnh phải đúng bằng 0.18"


BAI = [
    ("Bài 1: Sinkhorn", _t1),
    ("Bài 2: một bước mHC", _t2),
    ("Bài 3: vì sao cần ngẫu nhiên kép", _t3),
    ("Bài 4: Newton–Schulz (Muon)", _t4),
    ("Bài 5: chỉnh RMS bước cập nhật", _t5),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
