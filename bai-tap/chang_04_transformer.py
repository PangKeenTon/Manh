"""
Chặng 4 · Transformer: bài tập code
===================================
Bài đọc liên quan: kien-thuc/transformer.md, attention.md, residual.md, rmsnorm.md,
ffn-swiglu.md, rope.md, mha-gqa-mla.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_04_transformer.py
Lời giải: loi-giai/chang_04_transformer.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 4 · Transformer"


def softmax(z, axis=-1):
    """Đã viết sẵn (bạn đã làm ở chặng 1)."""
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# Bài 1. Attention nhân quả: softmax(Q K^T / sqrt(d) + mặt_nạ) V
# Mặt nạ: vị trí i chỉ được nhìn vị trí j ≤ i (j > i thì cộng -vô cùng).
def attention(Q, K, V, nhan_qua=True):
    """Q: (T, d), K: (S, d), V: (S, dv). Khi nhan_qua=True thì T == S. Trả về (T, dv)."""
    raise NotImplementedError


# Bài 2. Multi-head attention: chia d thành n_head phần, chạy attention trên từng phần, rồi nối lại.
def multi_head_attention(X, Wq, Wk, Wv, Wo, n_head):
    """X: (T, d). Wq, Wk, Wv, Wo: (d, d). Q = X@Wq ...; head h dùng cột [h*dh:(h+1)*dh], dh = d/n_head.
    Nối đầu ra các head theo cột rồi nhân Wo. Trả về (T, d)."""
    raise NotImplementedError


# Bài 3. RMSNorm: x / sqrt(trung_bình(x^2) + eps) * g   (tính theo chiều cuối)
def rmsnorm(x, g, eps=1e-6):
    raise NotImplementedError


# Bài 4. FFN SwiGLU (cách đặt tên giống code DeepSeek): w2( silu(x @ w1) * (x @ w3) )
def swiglu_ffn(x, w1, w3, w2):
    """x: (T, d), w1, w3: (d, h), w2: (h, d)."""
    raise NotImplementedError


# Bài 5. RoPE: chia vector thành các cặp kề nhau (x[0],x[1]), (x[2],x[3]), ...
# Cặp thứ i quay một góc pos * theta_i, với theta_i = base^(-2i/d):
#   (a, b) -> (a*cos - b*sin, a*sin + b*cos)
def rope(x, pos, base=10000.0):
    """x: (d,) với d chẵn, pos: số nguyên. Trả về vector đã quay (d,)."""
    raise NotImplementedError


# Bài 6. Một khối Transformer kiểu pre-norm:
#   x = x + MHA(rmsnorm(x));  x = x + FFN(rmsnorm(x))
def khoi_transformer(X, p, n_head):
    """p: dict có các khóa g1, Wq, Wk, Wv, Wo, g2, w1, w3, w2. Dùng các hàm ở trên."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _tao(seed, *shapes):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=s) for s in shapes]


def _t1(ns):
    f = ns["attention"]
    Q, K, V = _tao(0, (4, 8), (4, 8), (4, 3))
    out = f(Q, K, V)
    assert out.shape == (4, 3), f"kích thước phải là (4, 3), bạn ra {out.shape}"
    assert np.allclose(out[0], V[0]), "vị trí 0 chỉ nhìn được chính nó, nên đầu ra phải bằng V[0]"
    out0 = f(np.zeros((4, 8)), K, V)
    assert np.allclose(out0[3], V.mean(axis=0)), "Q = 0 thì mọi điểm bằng nhau: vị trí 3 lấy trung bình V[0..3]"
    assert np.allclose(out0[1], V[:2].mean(axis=0)), "vị trí 1 chỉ lấy trung bình V[0..1] (mặt nạ nhân quả)"
    V2 = V.copy()
    V2[3] += 100
    assert np.allclose(f(Q, K, V2)[:3], out[:3]), "thay đổi token tương lai không được làm đổi đầu ra quá khứ"
    full = f(Q, K, V, nhan_qua=False)
    assert not np.allclose(full[0], V[0]), "nhan_qua=False thì vị trí 0 được nhìn mọi vị trí"


def _t2(ns):
    f, att = ns["multi_head_attention"], ns["attention"]
    X, Wq, Wk, Wv = _tao(1, (5, 8), (8, 8), (8, 8), (8, 8))
    I = np.eye(8)
    out1 = f(X, Wq, Wk, Wv, I, 1)
    assert np.allclose(out1, att(X @ Wq, X @ Wk, X @ Wv)), "với 1 head, MHA phải bằng attention thường"
    out2 = f(X, Wq, Wk, Wv, I, 2)
    assert np.allclose(out2[:, 4:], att((X @ Wq)[:, 4:], (X @ Wk)[:, 4:], (X @ Wv)[:, 4:])), "head 2 phải dùng cột 4..7"
    assert not np.allclose(out1, out2), "2 head phải khác 1 head"


def _t3(ns):
    f = ns["rmsnorm"]
    x = np.array([3.0, 4.0])
    y = f(x, np.ones(2), eps=0.0)
    assert np.allclose(y, x / np.sqrt(12.5)), "RMS của [3,4] là sqrt((9+16)/2) = sqrt(12.5)"
    assert np.allclose(f(10 * x, np.ones(2)), y, atol=1e-6), "RMSNorm không đổi khi nhân x với một số dương"
    assert np.allclose(f(x, np.array([2.0, 0.5]), eps=0.0), y * [2.0, 0.5]), "nhớ nhân với g"


def _t4(ns):
    f = ns["swiglu_ffn"]
    x = np.array([[1.0, 0.0]])
    w1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    w3 = np.array([[2.0, 3.0], [0.0, 0.0]])
    w2 = np.eye(2)
    s = 1 / (1 + np.exp(-1.0))
    assert np.allclose(f(x, w1, w3, w2), [[s * 2, 0.0]]), "silu(1)*2 = 2*sigmoid(1) ở cột 0; silu(0)*3 = 0 ở cột 1"


def _t5(ns):
    f = ns["rope"]
    q, k = _tao(2, (8,), (8,))
    assert np.isclose(np.linalg.norm(f(q, 7)), np.linalg.norm(q)), "phép quay không được đổi độ dài vector"
    assert np.allclose(f(q, 0), q), "pos = 0 thì không quay"
    d1 = f(q, 10) @ f(k, 7)
    d2 = f(q, 103) @ f(k, 100)
    assert np.isclose(d1, d2), "q·k sau RoPE chỉ phụ thuộc khoảng cách (10-7 = 103-100 = 3)"
    assert np.allclose(f(np.array([1.0, 0.0]), 1), [np.cos(1), np.sin(1)]), "d=2: cặp đầu quay góc 1 radian"


def _t6(ns):
    f = ns["khoi_transformer"]
    X, Wq, Wk, Wv, w1, w3 = _tao(3, (4, 8), (8, 8), (8, 8), (8, 8), (8, 16), (8, 16))
    p = dict(g1=np.ones(8), Wq=Wq, Wk=Wk, Wv=Wv, Wo=np.zeros((8, 8)), g2=np.ones(8), w1=w1, w3=w3, w2=np.zeros((16, 8)))
    assert np.allclose(f(X, p, 2), X), "Wo = 0 và w2 = 0 thì nhánh nào cũng ra 0: nhờ residual, đầu ra = đầu vào"
    p["Wo"] = np.eye(8)
    p["w2"] = _tao(4, (16, 8))[0]
    Y = f(X, p, 2)
    X2 = X.copy()
    X2[3] += 5
    assert np.allclose(f(X2, p, 2)[:3], Y[:3]), "khối Transformer vẫn phải nhân quả"


BAI = [
    ("Bài 1: attention nhân quả", _t1),
    ("Bài 2: multi-head attention", _t2),
    ("Bài 3: RMSNorm", _t3),
    ("Bài 4: SwiGLU", _t4),
    ("Bài 5: RoPE", _t5),
    ("Bài 6: khối Transformer", _t6),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
