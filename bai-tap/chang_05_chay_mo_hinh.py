"""
Chặng 5 · Chạy mô hình trên phần cứng: bài tập code
===================================================
Bài đọc liên quan: kien-thuc/kv-cache.md, prefill-decode.md, flash-attention.md,
luong-tu-hoa.md, speculative-decoding.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_05_chay_mo_hinh.py
Lời giải: loi-giai/chang_05_chay_mo_hinh.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 5 · Chạy mô hình trên phần cứng"


# Bài 1. Số byte KV cache cho MỖI token: 2 (K và V) × số lớp × số KV head × head_dim × số byte/số.
def kv_byte_moi_token(n_lop, n_kv_head, head_dim, byte_moi_so):
    raise NotImplementedError


# Bài 2. Decode với KV cache: mỗi bước chỉ có q, k, v của token MỚI.
# Lưu k, v vào cache, rồi cho q attention lên mọi k, v đã lưu (gồm cả token mới).
class KVCache:
    def __init__(self):
        self.K = []
        self.V = []

    def buoc(self, q, k, v):
        """q, k: (d,), v: (dv,). Trả về đầu ra attention (dv,) của token mới."""
        raise NotImplementedError


# Bài 3. "Online softmax" (ý tưởng cốt lõi của FlashAttention): duyệt K, V theo từng khối,
# chỉ giữ 3 thứ: max điểm m, tổng mũ l, và tổng có trọng số o. Gặp khối mới có max lớn hơn
# thì nhân lại (rescale) l và o với exp(m_cũ - m_mới). Cuối cùng trả về o / l.
def attention_theo_khoi(q, K, V, khoi):
    """q: (d,), K: (S, d), V: (S, dv). Không được tính softmax trên toàn bộ S một lúc."""
    raise NotImplementedError


# Bài 4. Lượng tử hóa INT8 đối xứng theo khối: s = max|x| / 127, q = round(x / s).
def luong_tu_int8(x):
    """x: (n,). Trả về (q kiểu int8, s). Khôi phục: q * s."""
    raise NotImplementedError


# Bài 5. Lượng tử hóa FP4 E2M1 theo khối (xem luong-tu-hoa.md):
# s = max|x| / 6; mỗi x/s làm tròn về giá trị GẦN NHẤT trong lưới E2M1 (có dấu).
LUOI_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def luong_tu_fp4(x):
    """x: (n,). Trả về giá trị đã khôi phục s * q (n,)."""
    raise NotImplementedError


# Bài 6. Speculative decoding kiểu tham lam: mô hình nháp đề xuất `nhap` (k token).
# Mô hình lớn chạy một lần, cho ra `lon` gồm k+1 token: lon[i] là token nó sẽ chọn tại vị trí i.
# Chấp nhận nháp cho đến token sai đầu tiên; tại đó lấy token của mô hình lớn.
# Nếu đúng hết thì được thêm lon[k] miễn phí.
def xac_minh_nhap(nhap, lon):
    """Trả về list token được chấp nhận trong bước này."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _attn_day_du(q, K, V):
    d = q @ K.T / np.sqrt(q.shape[0])
    w = np.exp(d - d.max())
    return (w / w.sum()) @ V


def _t1(ns):
    f = ns["kv_byte_moi_token"]
    assert f(95, 8, 128, 2) == 389120, "DeepSeek LLM 67B (95 lớp, 8 KV head, 128 chiều, BF16) ≈ 389.120 byte/token"
    assert f(32, 32, 128, 2) == 524288, "mô hình 32 lớp MHA 32 head: 512 KB mỗi token!"


def _t2(ns):
    rng = np.random.default_rng(0)
    Q, K, V = rng.normal(size=(6, 4)), rng.normal(size=(6, 4)), rng.normal(size=(6, 3))
    c = ns["KVCache"]()
    for t in range(6):
        out = c.buoc(Q[t], K[t], V[t])
        assert np.allclose(out, _attn_day_du(Q[t], K[: t + 1], V[: t + 1])), f"bước {t}: phải bằng attention trên token 0..{t}"
    assert len(c.K) == 6, "cache phải giữ đủ 6 token"


def _t3(ns):
    f = ns["attention_theo_khoi"]
    rng = np.random.default_rng(1)
    q, K, V = rng.normal(size=8) * 5, rng.normal(size=(37, 8)), rng.normal(size=(37, 2))
    for khoi in (1, 4, 10, 37):
        assert np.allclose(f(q, K, V, khoi), _attn_day_du(q, K, V)), f"khối = {khoi}: kết quả phải giống hệt attention thường"


def _t4(ns):
    f = ns["luong_tu_int8"]
    x = np.array([0.5, -1.27, 0.003, 1.0])
    q, s = f(x)
    assert q.dtype == np.int8, "q phải có kiểu int8"
    assert np.isclose(s, 0.01) and q[1] == -127, "max|x| = 1.27 nên s = 0.01 và -1.27 → -127"
    assert np.all(np.abs(q * s - x) <= s / 2 + 1e-12), "sai số mỗi số không được vượt quá s/2"


def _t5(ns):
    f = ns["luong_tu_fp4"]
    out = f(np.array([0.30, -1.20, 2.70, 0.05]))
    assert np.allclose(out, [0.225, -1.35, 2.70, 0.0]), f"ví dụ trong luong-tu-hoa.md phải ra [0.225, -1.35, 2.7, 0], bạn ra {out}"


def _t6(ns):
    f = ns["xac_minh_nhap"]
    assert f([5, 7, 9], [5, 7, 9, 2]) == [5, 7, 9, 2], "đúng hết: 3 token nháp + 1 token thưởng"
    assert f([5, 7, 9], [5, 8, 9, 2]) == [5, 8], "sai ở vị trí 1: giữ 5, thay 7 bằng 8, bỏ phần sau"
    assert f([5, 7, 9], [1, 7, 9, 2]) == [1], "sai ngay đầu: vẫn được 1 token (như decode thường)"


BAI = [
    ("Bài 1: kích thước KV cache", _t1),
    ("Bài 2: decode với KV cache", _t2),
    ("Bài 3: online softmax (FlashAttention)", _t3),
    ("Bài 4: lượng tử hóa INT8", _t4),
    ("Bài 5: lượng tử hóa FP4 E2M1", _t5),
    ("Bài 6: xác minh token nháp", _t6),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
