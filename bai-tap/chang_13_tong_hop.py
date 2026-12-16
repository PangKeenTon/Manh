"""
Chặng 13 · Tổng hợp: một "DeepSeek tí hon": bài tập code
========================================================
Bài đọc liên quan: kien-thuc/deepseek-v41.md, GIAI_THICH_DeepSeek_V4.1_Flash.md

Chặng này ghép những gì bạn đã làm thành một mô hình ngôn ngữ nhỏ có:
embedding → nhiều lớp (attention nhân quả + MoE), nối bằng mHC 2 luồng → logits.
Trọng số là số ngẫu nhiên (chưa huấn luyện), nên mô hình "nói nhảm", nhưng mọi phép tính
đều đúng kiểu DeepSeek. Bạn được phép chép lại hàm từ các chặng trước.

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_13_tong_hop.py
Lời giải: loi-giai/chang_13_tong_hop.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 13 · Tổng hợp"


# Bài 1. Số tham số chuyên gia được KÍCH HOẠT mỗi token (mỗi chuyên gia SwiGLU có 3 ma trận dim × inter).
def tham_so_chuyen_gia_kich_hoat(dim, inter, n_lop, n_chon, n_chung):
    raise NotImplementedError


# Bài 2. Bộ nhớ KV toàn cục (GB, 1 GB = 1e9 byte) cho n_token, với số byte/token cho trước.
def kv_gb(byte_moi_token, n_token):
    raise NotImplementedError


# Bài 3. Mô hình tí hon. Trọng số P do tao_tham_so() bên dưới tạo sẵn. Dùng eps = 1e-6 cho mọi RMSNorm.
#
#   X = 2 bản sao của P["E"][ids]                         # (n=2 luồng, T, d)
#   với mỗi lớp L trong P["lop"]:
#       h  = tổng_i L["A"][i] * X[i]                         # mHC: trộn 2 luồng thành 1 đầu vào (T, d)
#       a  = multi-head attention NHÂN QUẢ của rmsnorm(h, L["g1"]), 2 head,
#            Q = .@L["Wq"], K = .@L["Wk"], V = .@L["Wv"], đầu ra nối các head rồi @ L["Wo"]
#       X  = B @ X + C * a       tức là X_moi[i] = tổng_j L["B"][i, j] * X[j] + L["C"][i] * a
#       h  = tổng_i L["A"][i] * X[i]
#       u  = rmsnorm(h, L["g2"])
#       với mỗi token: điểm = sqrtsoftplus(u_t @ L["router"].T); chọn 2 chuyên gia điểm cao nhất;
#            trọng số = điểm của 2 chuyên gia đó chia cho tổng của chúng (không có bias);
#            m_t = swiglu(u_t, *L["chung"]) + tổng trọng_số * swiglu(u_t, *L["chuyen_gia"][e])
#            với swiglu(x, w1, w3, w2) = (silu(x @ w1) * (x @ w3)) @ w2
#       X  = B @ X + C * m       (giống trên)
#   logits = rmsnorm(trung bình 2 luồng của X, P["g_cuoi"]) @ P["E"].T     # (T, V)
def mo_hinh_ti_hon(ids, P):
    raise NotImplementedError


# Bài 4. Sinh tham lam: lặp so_token lần: tính logits cho toàn bộ chuỗi, lấy argmax ở vị trí cuối, nối vào.
def sinh(ids, P, so_token):
    """Trả về list gồm ids ban đầu + so_token token mới.
    (Mô hình chưa huấn luyện, dùng chung bảng embedding ở đầu vào và đầu ra, nên hay lặp lại token cuối.)"""
    raise NotImplementedError


def tao_tham_so(seed=0, V=50, d=16, n_lop=2, n_cg=4, inter=32):
    """Đã viết sẵn: tạo trọng số ngẫu nhiên cho mô hình tí hon."""
    rng = np.random.default_rng(seed)

    def w(*s, scale=None):
        return rng.normal(size=s) * (scale if scale is not None else s[0] ** -0.5)

    def ffn():
        return (w(d, inter), w(d, inter), w(inter, d))

    lop = []
    for _ in range(n_lop):
        B = np.exp(rng.normal(size=(2, 2)))
        for _ in range(20):                                   # Sinkhorn → ngẫu nhiên kép
            B = B / B.sum(axis=1, keepdims=True)
            B = B / B.sum(axis=0, keepdims=True)
        lop.append(dict(
            A=1 / (1 + np.exp(-rng.normal(size=2))), B=B, C=2 / (1 + np.exp(-rng.normal(size=2))),
            g1=np.ones(d), Wq=w(d, d), Wk=w(d, d), Wv=w(d, d), Wo=w(d, d),
            g2=np.ones(d), router=w(n_cg, d, scale=d ** -0.5), chung=ffn(),
            chuyen_gia=[ffn() for _ in range(n_cg)],
        ))
    return dict(E=w(V, d, scale=1.0), lop=lop, g_cuoi=np.ones(d))


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["tham_so_chuyen_gia_kich_hoat"]
    assert f(5120, 2304, 40, 6, 1) == 40 * 7 * 3 * 5120 * 2304, "V4.1: 6 chuyên gia chọn + 1 chung, 40 lớp ≈ 9,9 tỷ"


def _t2(ns):
    f = ns["kv_gb"]
    assert np.isclose(f(890, 1_000_000), 0.89), "V4.1: 1 triệu token chỉ cần 0,89 GB KV toàn cục"
    assert np.isclose(f(61 * 576 * 2, 1_000_000), 70.272), "V3 (MLA, BF16): khoảng 70 GB"


def _t3(ns):
    f = ns["mo_hinh_ti_hon"]
    P = tao_tham_so()
    ids = [3, 14, 15, 9, 2, 6]
    z = f(ids, P)
    assert z.shape == (6, 50), f"logits phải có kích thước (6, 50), bạn ra {np.shape(z)}"
    z2 = f(ids[:4] + [40, 41], P)
    assert np.allclose(z[:4], z2[:4]), "đổi token tương lai không được làm đổi logits quá khứ (nhân quả)"
    assert np.isclose(z[0, 0], _MOC_0, rtol=1e-6) and np.isclose(z[5].sum(), _MOC_1, rtol=1e-6), \
        "kết quả chưa khớp đặc tả; kiểm tra lại từng bước (eps = 1e-6, mHC, top-2, softmax trong attention...)"


def _t4(ns):
    f = ns["sinh"]
    P = tao_tham_so()
    out = f([3, 14], P, 5)
    assert len(out) == 7 and out[:2] == [3, 14], "phải giữ 2 token đầu và thêm 5 token"
    assert out == f([3, 14], P, 5), "sinh tham lam phải cho kết quả giống nhau mỗi lần"
    assert out == _MOC_SINH, "chuỗi sinh ra chưa khớp lời giải (bài 3 đã đúng chưa?)"


# Giá trị tham chiếu tính từ lời giải mẫu (để chấm bài 3, 4)
_MOC_0 = -2.2231357474882887
_MOC_1 = -40.85592706240249
_MOC_SINH = [3, 14, 14, 14, 14, 14, 14]

BAI = [
    ("Bài 1: tham số chuyên gia kích hoạt", _t1),
    ("Bài 2: KV cache 1 triệu token", _t2),
    ("Bài 3: mô hình tí hon", _t3),
    ("Bài 4: sinh văn bản", _t4),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
