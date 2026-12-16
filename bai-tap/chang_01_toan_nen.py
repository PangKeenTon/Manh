"""
Chặng 1 · Toán nền: bài tập code
================================
Bài đọc liên quan: kien-thuc/vector.md, ma-tran.md, softmax.md, ham-kich-hoat.md

Cách làm:
  1. Thay mỗi dòng `raise NotImplementedError` bằng code của bạn.
  2. Chạy:  python chang_01_toan_nen.py
  3. ✅ là đúng, ❌ là sai (có gợi ý), ⏳ là chưa làm.
  Lời giải: loi-giai/chang_01_toan_nen.py (cố tự làm trước đã!)

Ở bài 1–3, hãy dùng vòng lặp `for` thay vì hàm có sẵn của NumPy,
để hiểu phép tính thực sự làm gì. Từ bài 4 thì dùng NumPy thoải mái.
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 1 · Toán nền"


# Bài 1. Tích vô hướng: a · b = a[0]*b[0] + a[1]*b[1] + ...
def tich_vo_huong(a, b):
    """a, b: list số cùng độ dài. Trả về một số."""
    raise NotImplementedError


# Bài 2. Độ giống cosine = (a · b) / (|a| * |b|), với |a| = căn(a · a)
def cosine(a, b):
    """Trả về số trong [-1, 1]. Dùng lại tich_vo_huong."""
    raise NotImplementedError


# Bài 3. Nhân ma trận với vector: y[i] = hàng i của W · x
def nhan_ma_tran_vector(W, x):
    """W: list các hàng (m hàng, n cột), x: list n số. Trả về list m số."""
    raise NotImplementedError


# Bài 4. Softmax ỔN ĐỊNH SỐ: trừ max trước khi lấy mũ (exp) để không bị tràn số.
def softmax(z):
    """z: np.ndarray 1 chiều. Trả về mảng xác suất, tổng = 1."""
    raise NotImplementedError


# Bài 5. Hàm kích hoạt
def relu(x):
    """max(0, x), áp cho từng phần tử của np.ndarray."""
    raise NotImplementedError


def silu(x):
    """SiLU(x) = x * sigmoid(x) = x / (1 + e^-x)."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["tich_vo_huong"]
    assert f([1, 2, 3], [4, 0, -1]) == 1, "[1,2,3]·[4,0,-1] phải bằng 1"
    assert abs(f([0.9, 0.8, 0.1], [0.9, 0.7, 0.2]) - 1.39) < 1e-9, "ví dụ vua · hoàng phải ra 1.39"


def _t2(ns):
    f = ns["cosine"]
    assert abs(f([1, 0], [0, 1])) < 1e-9, "hai vector vuông góc thì cosine = 0"
    assert abs(f([1, 2], [2, 4]) - 1) < 1e-9, "hai vector cùng hướng thì cosine = 1"
    assert abs(f([1, 2], [-1, -2]) + 1) < 1e-9, "hai vector ngược hướng thì cosine = -1"


def _t3(ns):
    f = ns["nhan_ma_tran_vector"]
    y = f([[1, 0, 2], [0, 1, 1]], [3, 4, 5])
    assert list(y) == [13, 9], f"ví dụ trong ma-tran.md phải ra [13, 9], bạn ra {y}"


def _t4(ns):
    f = ns["softmax"]
    p = f(np.array([2.0, 1.0, 0.1]))
    assert np.allclose(p, [0.659, 0.242, 0.099], atol=1e-3), f"softmax([2,1,0.1]) phải ≈ [0.659,0.242,0.099], bạn ra {p}"
    p = f(np.array([1000.0, 1000.0]))
    assert np.all(np.isfinite(p)) and np.allclose(p, [0.5, 0.5]), "softmax([1000,1000]) bị tràn số: nhớ trừ max trước khi exp"
    assert np.allclose(f(np.array([1.0, 2.0])), f(np.array([6.0, 7.0]))), "cộng cùng một số vào mọi phần tử không được làm đổi softmax"


def _t5(ns):
    x = np.array([-2.0, 0.0, 3.0])
    assert np.allclose(ns["relu"](x), [0, 0, 3]), "relu([-2,0,3]) phải là [0,0,3]"
    assert np.allclose(ns["silu"](x), [-2 / (1 + np.e**2), 0, 3 / (1 + np.e**-3)]), "silu sai, xem lại công thức x * sigmoid(x)"


BAI = [
    ("Bài 1: tích vô hướng", _t1),
    ("Bài 2: độ giống cosine", _t2),
    ("Bài 3: nhân ma trận với vector", _t3),
    ("Bài 4: softmax ổn định", _t4),
    ("Bài 5: ReLU và SiLU", _t5),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
