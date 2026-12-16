"""
Chặng 7 · Attention thưa và bài báo DeepSeek-V3.2: bài tập code
===============================================================
Bài đọc liên quan: kien-thuc/sparse-attention.md, indexer.md và repo hoc-deepseek-v32:
dsa.md, lightning-indexer.md, hadamard.md, kl-divergence.md, huan-luyen-indexer.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_07_dsa_v32.py
Lời giải: loi-giai/chang_07_dsa_v32.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 7 · Attention thưa và DeepSeek-V3.2"


# Bài 1. Điểm của lightning indexer (công thức 1 của V3.2):
#   I[s] = sum_j  w[j] * ReLU( q[j] · k[s] )
def diem_indexer(q, w, K):
    """q: (H, d) query của H head indexer, w: (H,) trọng số head, K: (S, d) một key cho mỗi token.
    Trả về I: (S,)."""
    raise NotImplementedError


# Bài 2. Chọn top-k NHÂN QUẢ cho query ở vị trí t: chỉ xét s ≤ t.
def chon_topk(I, t, k):
    """Trả về mảng chỉ số đã SẮP TĂNG DẦN (tối đa k phần tử, ít hơn nếu t+1 < k)."""
    raise NotImplementedError


# Bài 3. Attention thưa (công thức 2): query chỉ attention lên các key được chọn.
def attention_thua(q, K, V, chon):
    """q: (d,), K: (S, d), V: (S, dv), chon: mảng chỉ số. Trả về (dv,)."""
    raise NotImplementedError


# Bài 4. Ma trận Hadamard chuẩn hóa: H_1 = [[1]], H_2n = [[H, H], [H, -H]] / sqrt(2)
def hadamard(n):
    """n là lũy thừa của 2. Trả về (n, n)."""
    raise NotImplementedError


# Bài 5. KL divergence: D(p || q) = sum p_i * log(p_i / q_i), bỏ qua các i có p_i = 0.
def kl(p, q):
    raise NotImplementedError


# Bài 6. Phân phối mục tiêu cho indexer (huan-luyen-indexer.md): cộng điểm attention của
# mọi head rồi chuẩn hóa theo token để tổng = 1.
def phan_phoi_muc_tieu(A):
    """A: (H, S) trọng số attention của H head cho một query. Trả về (S,)."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["diem_indexer"]
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    w = np.array([2.0, 1.0])
    K = np.array([[1.0, 1.0], [-1.0, 3.0], [-2.0, -2.0]])
    assert np.allclose(f(q, w, K), [3.0, 3.0, 0.0]), "token 1: 2*ReLU(-1) + 1*ReLU(3) = 3; token 2: mọi tích âm nên 0"


def _t2(ns):
    f = ns["chon_topk"]
    I = np.array([5.0, 1.0, 9.0, 3.0, 100.0])
    assert list(f(I, 3, 2)) == [0, 2], "t=3: không được nhìn token 4 (tương lai) dù điểm 100"
    assert list(f(I, 1, 5)) == [0, 1], "t=1 chỉ có 2 token để chọn"


def _t3(ns):
    f = ns["attention_thua"]
    rng = np.random.default_rng(0)
    q, K, V = rng.normal(size=4), rng.normal(size=(6, 4)), rng.normal(size=(6, 2))
    d = K @ q / 2
    w = np.exp(d - d.max())
    day_du = (w / w.sum()) @ V
    assert np.allclose(f(q, K, V, np.arange(6)), day_du), "chọn mọi token thì phải bằng attention đầy đủ"
    assert np.allclose(f(q, K, V, np.array([3])), V[3]), "chỉ chọn 1 token thì đầu ra = V của token đó"


def _t4(ns):
    f = ns["hadamard"]
    H = f(8)
    assert H.shape == (8, 8) and np.allclose(H @ H.T, np.eye(8)), "H phải trực giao: H @ H.T = I"
    q, k = np.random.default_rng(1).normal(size=(2, 8))
    assert np.isclose((H @ q) @ (H @ k), q @ k), "quay bằng H không đổi tích vô hướng"
    x = f(4) @ np.array([100.0, 1.0, 1.0, 1.0])
    assert np.allclose(np.sort(np.abs(x)), [49.5, 49.5, 49.5, 51.5]), "ví dụ trong hadamard.md: giá trị ngoại lai bị trải đều"


def _t5(ns):
    f = ns["kl"]
    p = np.array([0.5, 0.5, 0.0])
    assert np.isclose(f(p, p), 0), "KL(p||p) = 0"
    assert np.isclose(f(p, np.array([0.25, 0.25, 0.5])), np.log(2)), "0.5 ln2 + 0.5 ln2 = ln 2"
    a, b = np.array([0.9, 0.1]), np.array([0.5, 0.5])
    assert not np.isclose(f(a, b), f(b, a)), "KL không đối xứng"


def _t6(ns):
    f = ns["phan_phoi_muc_tieu"]
    A = np.array([[0.5, 0.5, 0.0], [0.1, 0.1, 0.8]])
    assert np.allclose(f(A), [0.3, 0.3, 0.4])


BAI = [
    ("Bài 1: điểm lightning indexer", _t1),
    ("Bài 2: chọn top-k nhân quả", _t2),
    ("Bài 3: attention thưa", _t3),
    ("Bài 4: ma trận Hadamard", _t4),
    ("Bài 5: KL divergence", _t5),
    ("Bài 6: phân phối mục tiêu của indexer", _t6),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
