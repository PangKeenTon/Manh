"""
Chặng 2 · Mạng nơ-ron và huấn luyện: bài tập code
=================================================
Bài đọc liên quan: kien-thuc/mang-no-ron.md, tham-so.md, ham-mat-mat.md,
gradient-descent.md, optimizer.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_02_mang_no_ron.py
Lời giải: loi-giai/chang_02_mang_no_ron.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 2 · Mạng nơ-ron và huấn luyện"


# Bài 1. Đếm tham số của một mạng gồm các lớp tuyến tính có bias.
def dem_tham_so(kich_thuoc):
    """kich_thuoc: ví dụ [784, 128, 10] nghĩa là lớp 784→128 rồi 128→10.
    Mỗi lớp a→b có a*b trọng số + b bias. Trả về tổng số tham số."""
    raise NotImplementedError


# Bài 2. Lan truyền xuôi của mạng 2 lớp: out = ReLU(x @ W1 + b1) @ W2 + b2
def mlp_xuoi(x, W1, b1, W2, b2):
    """x: (N, d_in). Trả về (N, d_out)."""
    raise NotImplementedError


# Bài 3. Cross-entropy: -log(softmax(logits)[dap_an]).
# Gợi ý: log softmax(z)[i] = z[i] - max(z) - log(sum(exp(z - max(z)))) để không tràn số.
def cross_entropy(logits, dap_an):
    """logits: (V,), dap_an: số nguyên. Trả về một số ≥ 0."""
    raise NotImplementedError


# Bài 4. Một bước gradient descent cho hồi quy tuyến tính y ≈ w*x + b,
# với mất mát L = trung bình (w*x + b - y)^2.
#   dL/dw = trung bình 2*(w*x + b - y)*x,   dL/db = trung bình 2*(w*x + b - y)
def buoc_gd(w, b, x, y, lr):
    """x, y: np.ndarray (N,). Trả về (w_moi, b_moi) = (w - lr*dL/dw, b - lr*dL/db)."""
    raise NotImplementedError


# Bài 5. Một bước Adam (xem optimizer.md):
#   m = b1*m + (1-b1)*g ;  v = b2*v + (1-b2)*g^2
#   m_hat = m/(1-b1^t) ;   v_hat = v/(1-b2^t)
#   theta = theta - lr * m_hat / (sqrt(v_hat) + eps)
def buoc_adam(theta, g, m, v, t, lr=0.1, b1=0.9, b2=0.999, eps=1e-8):
    """t bắt đầu từ 1. Trả về (theta_moi, m_moi, v_moi)."""
    raise NotImplementedError


# Bài 6 (nâng cao). Lan truyền ngược cho mạng h = ReLU(x @ W1), out = h @ W2,
# mất mát L = 0.5 * trung bình theo N của (out - y)^2.
def lan_truyen_nguoc(x, y, W1, W2):
    """x: (N,d), y: (N,1), W1: (d,h), W2: (h,1). Trả về (dL/dW1, dL/dW2)."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["dem_tham_so"]
    assert f([784, 128, 10]) == 101770, "784*128+128 + 128*10+10 = 101770"
    assert f([3, 2]) == 8


def _t2(ns):
    f = ns["mlp_xuoi"]
    x = np.array([[1.0, -1.0]])
    W1 = np.array([[1.0, 2.0], [3.0, -1.0]])
    b1 = np.array([0.0, 1.0])
    W2 = np.array([[1.0], [1.0]])
    b2 = np.array([0.5])
    out = f(x, W1, b1, W2, b2)
    # x@W1+b1 = [-2, 4] → ReLU → [0, 4] → @W2 + b2 = 4.5
    assert out.shape == (1, 1) and np.isclose(out[0, 0], 4.5), f"phải ra [[4.5]], bạn ra {out}"


def _t3(ns):
    f = ns["cross_entropy"]
    assert np.isclose(f(np.array([0.0, 0.0]), 0), np.log(2)), "hai lựa chọn ngang nhau: mất mát = ln 2 ≈ 0.693"
    assert np.isclose(f(np.array([1000.0, 0.0]), 0), 0, atol=1e-6), "bị tràn số? dùng mẹo trừ max"
    assert np.isclose(f(np.array([2.0, 1.0, 0.1]), 2), 2.317, atol=1e-3), "softmax([2,1,0.1])[2] ≈ 0.0986 nên mất mát ≈ 2.317"


def _t4(ns):
    f = ns["buoc_gd"]
    x = np.linspace(-1, 1, 50)
    y = 3 * x + 2
    w, b = 0.0, 0.0
    w1, b1 = f(w, b, x, y, 0.1)
    assert np.isclose(b1, 0.4) and np.isclose(w1, 0.1 * 2 * np.mean(3 * x * x)), "bước đầu tiên sai, kiểm tra lại đạo hàm"
    for _ in range(500):
        w, b = f(w, b, x, y, 0.1)
    assert abs(w - 3) < 1e-3 and abs(b - 2) < 1e-3, f"sau 500 bước phải học được w≈3, b≈2; bạn ra w={w:.3f}, b={b:.3f}"


def _t5(ns):
    f = ns["buoc_adam"]
    th, m, v = f(0.0, 2.0, 0.0, 0.0, 1, lr=0.1)
    assert np.isclose(th, -0.1, atol=1e-6), "bước Adam đầu tiên luôn dài ≈ lr (vì m_hat/sqrt(v_hat) = ±1)"
    th, m, v = 0.0, 0.0, 0.0
    for t in range(1, 501):
        th, m, v = f(th, 2 * (th - 5), m, v, t, lr=0.1)  # tối thiểu (θ-5)^2
    assert abs(th - 5) < 0.05, f"Adam phải đưa θ về gần 5, bạn ra {th}"


def _t6(ns):
    f = ns["lan_truyen_nguoc"]
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(5, 3)), rng.normal(size=(5, 1))
    W1, W2 = rng.normal(size=(3, 4)), rng.normal(size=(4, 1))

    def L(W1, W2):
        return 0.5 * np.mean((np.maximum(0, x @ W1) @ W2 - y) ** 2)

    dW1, dW2 = f(x, y, W1, W2)
    for W, dW, ten in ((W1, dW1, "W1"), (W2, dW2, "W2")):
        so = np.zeros_like(W)
        for i in np.ndindex(W.shape):
            Wp, Wm = W.copy(), W.copy()
            Wp[i] += 1e-6
            Wm[i] -= 1e-6
            so[i] = (L(Wp, W2) - L(Wm, W2)) / 2e-6 if ten == "W1" else (L(W1, Wp) - L(W1, Wm)) / 2e-6
        assert np.allclose(dW, so, atol=1e-5), f"gradient của {ten} không khớp đạo hàm số (sai phân hữu hạn)"


BAI = [
    ("Bài 1: đếm tham số", _t1),
    ("Bài 2: lan truyền xuôi", _t2),
    ("Bài 3: cross-entropy", _t3),
    ("Bài 4: gradient descent", _t4),
    ("Bài 5: Adam", _t5),
    ("Bài 6: lan truyền ngược (nâng cao)", _t6),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
