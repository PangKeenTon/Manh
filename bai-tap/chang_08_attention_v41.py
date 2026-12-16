"""
Chặng 8 · Attention nén của DeepSeek-V4.1: bài tập code
=======================================================
Bài đọc liên quan: kien-thuc/nen-kv.md, csa2.md, chia-se-kv-giua-lop.md,
hierarchical-sparse-indexer.md, ced.md, sliding-window-attention.md, kv-cache.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_08_attention_v41.py
Lời giải: loi-giai/chang_08_attention_v41.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 8 · Attention nén của V4.1"


# Bài 1. Bộ nén KV (giống `Compressor` trong model.py): gom từng nhóm m token liên tiếp thành 1 mục.
# Với mỗi nhóm và MỖI KÊNH c: trọng số = softmax theo m token của score[:, c];
# mục nén[c] = tổng trọng_số * kv[:, c]. Phần dư cuối (ít hơn m token) chưa được nén.
def nen_kv(kv, score, m):
    """kv, score: (T, d). Trả về (T // m, d)."""
    raise NotImplementedError


# Bài 2. Cửa sổ trượt: token t nhìn được các vị trí nào? (n_win token gần nhất, gồm cả t)
def cua_so_truot(t, n_win):
    """Trả về list chỉ số tăng dần."""
    raise NotImplementedError


# Bài 3. Indexer phân cấp, cấp 1: chia các vị trí thành khối `kich_thuoc_khoi`, điểm khối = MAX
# điểm trong khối, chọn `so_khoi` khối điểm cao nhất, trả về MỌI vị trí trong các khối đó.
def chon_ung_vien(I, kich_thuoc_khoi, so_khoi):
    """I: (N,), N chia hết cho kich_thuoc_khoi. Trả về mảng vị trí đã sắp tăng dần."""
    raise NotImplementedError


# Bài 4. Attention cuối cùng của CSA2: query nhìn CÙNG LÚC các mục SWA và các mục nén được chọn,
# chung MỘT softmax. Ở V4.1, K và V là cùng một vector (kiểu MLA), nên chỉ cần một mảng cho mỗi nguồn.
def attention_csa2(q, kv_swa, kv_nen, chon):
    """q: (d,), kv_swa: (W, d), kv_nen: (M, d), chon: chỉ số trong kv_nen. Trả về (d,)."""
    raise NotImplementedError


# Bài 5. Số byte KV toàn cục mỗi token của V4.1 (kv-cache.md, mục 2.4.4 của bài báo).
#  a) byte_fp4(n, khoi, byte_scale): n số 4 bit + một scale cho mỗi `khoi` số.
#  b) byte_moi_token(ty_le_cac_lop_full): mỗi lớp Full lưu 1 mục KV chính (512 kênh, khối 16, scale 1 byte)
#     và 1 mục indexer K (128 kênh, khối 32, scale 1 byte) cho mỗi `ty_le` token.
def byte_fp4(n, khoi, byte_scale=1):
    raise NotImplementedError


def byte_moi_token(ty_le_cac_lop_full):
    raise NotImplementedError


# Bài 6. Với ngữ cảnh N token, một query phải chấm điểm bao nhiêu vị trí qua mọi lớp?
#   "SWA" và "Reuse": 0;  "Full": N // ty_le;  "Reindex": min(N // ty_le, kich_thuoc_pool)
def tong_vi_tri_cham_diem(cac_lop, N, kich_thuoc_pool=16384):
    """cac_lop: list (che_do, ty_le)."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _cau_hinh_v41():
    lop = [("SWA", 1), ("SWA", 1)]
    for i in range(2, 20):
        lop.append(("Full" if i in (2, 8, 14) else "Reuse", 2))
    for i in range(20, 40):
        lop.append(("Full" if i == 20 else "Reindex" if i in (24, 28, 32, 36) else "Reuse", 1))
    return lop


def _t1(ns):
    f = ns["nen_kv"]
    kv = np.arange(10.0).reshape(5, 2)
    out = f(kv, np.zeros((5, 2)), 2)
    assert out.shape == (2, 2), "5 token, m = 2 → 2 mục (token cuối chờ nhóm sau)"
    assert np.allclose(out, [[1, 2], [5, 6]]), "score bằng nhau thì mục nén = trung bình nhóm"
    score = np.array([[50.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 50.0], [0, 0]])
    assert np.allclose(f(kv, score, 2), [[0, 2], [5, 7]], atol=1e-6), "mỗi KÊNH có softmax riêng của nó"


def _t2(ns):
    f = ns["cua_so_truot"]
    assert f(5, 3) == [3, 4, 5] and f(1, 3) == [0, 1], "cửa sổ 3: token 5 nhìn 3, 4, 5"


def _t3(ns):
    f = ns["chon_ung_vien"]
    I = np.array([0, 9, 0, 0,   1, 1, 1, 1,   0, 0, 0, 5,   2, 2, 2, 2.0])
    assert list(f(I, 4, 2)) == [0, 1, 2, 3, 8, 9, 10, 11], "khối 0 (max 9) và khối 2 (max 5) thắng; khối 3 có tổng lớn nhưng max chỉ 2"
    assert len(f(np.random.default_rng(0).normal(size=1_000_000 // 8 * 8), 8, 2048)) == 16384, "V4.1: 2048 khối × 8 = 16.384 ứng viên"


def _t4(ns):
    f = ns["attention_csa2"]
    rng = np.random.default_rng(0)
    q, swa, nen = rng.normal(size=4), rng.normal(size=(3, 4)), rng.normal(size=(10, 4))
    chon = np.array([1, 7])
    tat_ca = np.concatenate([swa, nen[chon]])
    d = tat_ca @ q / 2
    w = np.exp(d - d.max())
    assert np.allclose(f(q, swa, nen, chon), (w / w.sum()) @ tat_ca), "phải dùng MỘT softmax trên 3 mục SWA + 2 mục nén"


def _t5(ns):
    f, g = ns["byte_fp4"], ns["byte_moi_token"]
    assert f(512, 16) == 288, "KV chính: 512 số × 4 bit = 256 byte + 32 scale = 288"
    assert f(128, 32) == 68, "indexer K: 64 byte + 4 scale = 68"
    assert g([2, 2, 2, 1]) == 890, "3 lớp Full nén 2:1 ở encoder + 1 lớp Full ở decoder = 890 byte/token (Abstract của bài)"


def _t6(ns):
    f = ns["tong_vi_tri_cham_diem"]
    assert f(_cau_hinh_v41(), 1_000_000) == 3 * 500_000 + 1_000_000 + 4 * 16384
    khong_chia_se = [("SWA", 1)] * 2 + [("Full", 2)] * 18 + [("Full", 1)] * 20
    ty_le = f(khong_chia_se, 1_000_000) / f(_cau_hinh_v41(), 1_000_000)
    assert 11 < ty_le < 12, "nếu không chia sẻ chỉ mục, số điểm phải chấm gấp ~11 lần"


BAI = [
    ("Bài 1: bộ nén KV", _t1),
    ("Bài 2: cửa sổ trượt", _t2),
    ("Bài 3: chọn ứng viên theo khối", _t3),
    ("Bài 4: attention của CSA2", _t4),
    ("Bài 5: 890 byte mỗi token", _t5),
    ("Bài 6: chi phí indexer qua 40 lớp", _t6),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
