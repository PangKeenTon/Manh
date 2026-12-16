"""
Chặng 11 · DSpark và thị giác: bài tập code
===========================================
Bài đọc liên quan: kien-thuc/dspark.md, speculative-decoding.md, vision-transformer.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_11_dspark_vit.py
Lời giải: loi-giai/chang_11_dspark_vit.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 11 · DSpark và thị giác"


# Bài 1. "Đầu tự tin" của DSpark cho p[i] = xác suất token nháp thứ i được chấp nhận,
# BIẾT RẰNG các token trước nó đã được chấp nhận. Xác suất sống sót S_k = p[0] * p[1] * ... * p[k-1].
def xac_suat_song_sot(p):
    """Trả về mảng S cùng độ dài p."""
    raise NotImplementedError


# Bài 2. Gửi k token nháp đi kiểm tra thì kỳ vọng số token nháp được nhận là S_1 + ... + S_k.
# Mỗi lần kiểm tra luôn có thêm 1 token của mô hình lớn. Lần kiểm tra với k token mất thoi_gian(k).
# Chọn k (từ 0 đến len(p)) làm (1 + kỳ_vọng(k)) / thoi_gian(k) lớn nhất.
def chon_so_token_kiem_tra(p, thoi_gian):
    raise NotImplementedError


# Bài 3. Số token một ảnh chiếm (image_processor.py): cắt ô 14×14, gộp 3×3, nên lưới có
# gh = ceil((cao // 14) / 3) hàng và gw = ceil((rong // 14) / 3) cột; số token = gh * (gw + 1) + 2.
def so_token_anh(cao, rong):
    raise NotImplementedError


# Bài 4. Cắt ảnh (H, W, C) thành các ô p×p theo thứ tự hàng trước cột sau; mỗi ô duỗi thành vector.
def cat_patch(anh, p):
    """Trả về (số ô, p*p*C). Ô đầu tiên = anh[:p, :p].reshape(-1)."""
    raise NotImplementedError


# Bài 5. Pixel-unshuffle r×r: đặc trưng (H, W, C) → (H/r, W/r, r*r*C).
# Ô (i, j) của đầu ra = nối các vector F[i*r+dy, j*r+dx] theo thứ tự (dy, dx) = (0,0), (0,1), ..., (r-1,r-1).
def pixel_unshuffle(F, r):
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["xac_suat_song_sot"]
    assert np.allclose(f(np.array([0.9, 0.8, 0.5])), [0.9, 0.72, 0.36])


def _t2(ns):
    f = ns["chon_so_token_kiem_tra"]
    p = np.array([0.9, 0.8, 0.5, 0.2, 0.1])
    assert f(p, lambda k: 1.0) == 5, "kiểm tra không tốn thêm thời gian thì cứ gửi hết"
    assert f(p, lambda k: 1.0 + 0.3 * k) == 2, "mỗi token thêm 0.3 đơn vị thời gian: tốt nhất k = 2"
    assert f(np.array([0.1, 0.1]), lambda k: 1.0 + 0.5 * k) == 0, "nháp quá tệ thì không gửi gì"


def _t3(ns):
    f = ns["so_token_anh"]
    assert f(896, 896) == 508, "896×896: lưới 22×22 → 22*23+2 = 508"
    assert f(1302, 1302) == 994, "1302×1302: lưới 31×31 → 994"
    assert f(1344, 1344) == 1058, "1344×1344 ra 1058 > 1024, vì vậy code phải thu nhỏ ảnh"


def _t4(ns):
    f = ns["cat_patch"]
    anh = np.arange(4 * 6 * 3).reshape(4, 6, 3)
    o = f(anh, 2)
    assert o.shape == (6, 12), "ảnh 4×6 với ô 2×2: 2 hàng × 3 cột = 6 ô, mỗi ô 2*2*3 = 12 số"
    assert np.array_equal(o[0], anh[:2, :2].reshape(-1)) and np.array_equal(o[1], anh[:2, 2:4].reshape(-1))
    assert np.array_equal(o[3], anh[2:4, :2].reshape(-1)), "ô thứ 4 là hàng thứ 2, cột đầu"


def _t5(ns):
    f = ns["pixel_unshuffle"]
    F = np.arange(6 * 6 * 2).reshape(6, 6, 2)
    out = f(F, 3)
    assert out.shape == (2, 2, 18), "6×6×2 → 2×2×18 (số token giảm 9 lần, không mất thông tin)"
    assert np.array_equal(out[0, 1, :2], F[0, 3]) and np.array_equal(out[0, 1, 2:4], F[0, 4])
    assert np.array_equal(out[1, 0, 6:8], F[4, 0]), "(dy, dx) = (1, 0) nằm ở vị trí thứ 4, tức kênh 6..7"


BAI = [
    ("Bài 1: xác suất sống sót", _t1),
    ("Bài 2: chọn số token gửi kiểm tra", _t2),
    ("Bài 3: số token của một ảnh", _t3),
    ("Bài 4: cắt ảnh thành ô", _t4),
    ("Bài 5: pixel-unshuffle 3×3", _t5),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
