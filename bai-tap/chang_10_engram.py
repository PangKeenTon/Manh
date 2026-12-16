"""
Chặng 10 · Engram: bộ nhớ tra bảng: bài tập code
================================================
Bài đọc liên quan (repo hoc-engram): n-gram.md, nen-tokenizer.md, bam-da-head.md,
cong-ngu-canh.md; và kien-thuc/ham-bam.md, engram.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_10_engram.py
Lời giải: loi-giai/chang_10_engram.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 10 · Engram"


# Bài 1. Nén tokenizer: đưa một token về dạng chuẩn để các biến thể dùng chung một mã:
# bỏ khoảng trắng hai đầu, viết thường, bỏ dấu (gợi ý: unicodedata.normalize("NFKD", s)
# rồi bỏ các ký tự unicodedata.combining(c)); riêng "đ" phải tự đổi thành "d".
def chuan_hoa_token(s):
    raise NotImplementedError


# Bài 2. Lấy n-gram tại mỗi vị trí t: (x[t], x[t-1], ..., x[t-n+1]). Vị trí trước 0 thì dùng `pad`.
def trich_ngram(ids, n, pad=0):
    """Trả về list tuple, mỗi vị trí một tuple dài n."""
    raise NotImplementedError


# Bài 3. Băm nhân-XOR (giống engram_demo_v1.py):
#   mix = (x[t]*m[0]) XOR (x[t-1]*m[1]) XOR ... XOR (x[t-n+1]*m[n-1])
#   head k: chỉ số = mix mod cac_mod[k]
def bam_ngram(ids, n, he_so, cac_mod, pad=0):
    """ids: list số nguyên. Trả về np.ndarray (T, số head) kiểu int."""
    raise NotImplementedError


# Bài 4. Tìm số nguyên tố NHỎ NHẤT lớn hơn `bat_dau` và chưa có trong tập `da_dung`.
# Dùng nó để chọn kích thước bảng khác nhau cho từng head.
def so_nguyen_to_tiep(bat_dau, da_dung):
    raise NotImplementedError


# Bài 5. Cổng ngữ cảnh (cong-ngu-canh.md, code demo dòng 366–374):
#   s = (rmsnorm(k) · rmsnorm(h)) / sqrt(d)   (rmsnorm không có trọng số, eps = 1e-6)
#   alpha = sigmoid( sign(s) * sqrt(|s|) )
def cong_ngu_canh(k, h):
    """k: vector khóa từ bộ nhớ (d,), h: trạng thái ẩn hiện tại (d,). Trả về alpha trong (0, 1)."""
    raise NotImplementedError


# Bài 6. Tra bảng nhiều head rồi nối lại: head k lấy hàng bang[k][chi_so[t, k]].
def tra_bang(cac_bang, chi_so):
    """cac_bang: list H bảng, bảng k có kích thước (cac_mod[k], dh). chi_so: (T, H). Trả về (T, H*dh)."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["chuan_hoa_token"]
    assert f(" The") == f("the") == f("THE") == "the"
    assert f("  Việt") == "viet" and f("Đà") == "da", "nhớ bỏ dấu và đổi đ → d"


def _t2(ns):
    f = ns["trich_ngram"]
    assert f([7, 42, 5], 2, pad=0) == [(7, 0), (42, 7), (5, 42)]
    assert f([7, 42, 5], 3, pad=1)[1] == (42, 7, 1)


def _t3(ns):
    f = ns["bam_ngram"]
    h = f([7, 42], 2, [3, 5], [13, 17, 19])
    # t = 1: mix = (42*3) XOR (7*5) = 126 XOR 35 = 93
    assert h.shape == (2, 3), "2 vị trí × 3 head"
    assert list(h[1]) == [93 % 13, 93 % 17, 93 % 19], f"vị trí 1 phải ra [2, 8, 17], bạn ra {list(h[1])}"


def _t4(ns):
    f = ns["so_nguyen_to_tiep"]
    assert f(10, set()) == 11 and f(11, set()) == 13
    da = set()
    cac = []
    bat_dau = 99
    for _ in range(3):
        p = f(bat_dau, da)
        da.add(p)
        cac.append(p)
        bat_dau = p
    assert cac == [101, 103, 107], "3 head: kích thước bảng 101, 103, 107"
    assert f(100, {101}) == 103, "101 đã dùng rồi thì lấy 103"


def _t5(ns):
    f = ns["cong_ngu_canh"]
    d = 4
    h = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.isclose(f(h, h), 1 / (1 + np.exp(-np.sqrt(np.sqrt(d) / 1))), atol=1e-4), \
        "k trùng h: s = d/sqrt(d) = 2, alpha = sigmoid(sqrt 2)"
    assert np.isclose(f(-h, h), 1 - f(h, h), atol=1e-6), "k ngược chiều h: cổng gần đóng"
    assert np.isclose(f(np.array([1.0, -1, 1, -1]), h), 0.5), "k vuông góc h: s = 0, alpha = 0.5"


def _t6(ns):
    f = ns["tra_bang"]
    bang = [np.arange(6.0).reshape(3, 2), 10 + np.arange(10.0).reshape(5, 2)]
    out = f(bang, np.array([[2, 0], [1, 4]]))
    assert np.allclose(out, [[4, 5, 10, 11], [2, 3, 18, 19]])


BAI = [
    ("Bài 1: nén tokenizer", _t1),
    ("Bài 2: trích n-gram", _t2),
    ("Bài 3: băm nhân-XOR", _t3),
    ("Bài 4: số nguyên tố cho từng head", _t4),
    ("Bài 5: cổng ngữ cảnh", _t5),
    ("Bài 6: tra bảng nhiều head", _t6),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
