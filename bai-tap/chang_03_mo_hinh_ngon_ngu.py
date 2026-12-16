"""
Chặng 3 · Mô hình ngôn ngữ: bài tập code
========================================
Bài đọc liên quan: kien-thuc/token.md, embedding.md, mo-hinh-ngon-ngu.md, lay-mau.md

Cách làm: thay `raise NotImplementedError` bằng code, rồi chạy
    python chang_03_mo_hinh_ngon_ngu.py
Lời giải: loi-giai/chang_03_mo_hinh_ngon_ngu.py
"""
import numpy as np

from _kiemtra import chay

TEN_CHANG = "Chặng 3 · Mô hình ngôn ngữ"


# Bài 1. Một bước BPE: tìm cặp token kề nhau xuất hiện NHIỀU NHẤT (nếu hòa, chọn cặp
# xuất hiện đầu tiên trong chuỗi), rồi gộp mọi lần xuất hiện của cặp đó, quét từ trái sang phải.
def bpe_mot_buoc(tokens):
    """tokens: list chuỗi, ví dụ ['l','o','w',' ','l','o','w','e','r'].
    Trả về (cap, tokens_moi), ví dụ (('l','o'), ['lo','w',' ','lo','w','e','r'])."""
    raise NotImplementedError


# Bài 2. Embedding = tra hàng trong bảng. Hãy tính nó bằng phép nhân ma trận
# one-hot @ E (KHÔNG dùng E[ids]), để thấy hai cách là một.
def embedding_bang_one_hot(E, ids):
    """E: (V, d), ids: list số nguyên. Trả về (len(ids), d)."""
    raise NotImplementedError


# Bài 3. Mô hình bigram: P(b | a) = số lần cặp (a, b) xuất hiện / số lần a đứng trước một token nào đó.
def hoc_bigram(cac_cau):
    """cac_cau: list các list token. Trả về dict: P[a][b] = xác suất."""
    raise NotImplementedError


# Bài 4. Temperature: softmax(logits / T)
def ap_temperature(logits, T):
    raise NotImplementedError


# Bài 5. Top-p: sắp xác suất giảm dần, giữ nhóm nhỏ nhất có tổng ≥ p, bỏ phần còn lại
# (đặt bằng 0), rồi chia lại cho tổng mới. Trả về mảng cùng thứ tự với đầu vào.
def top_p(probs, p):
    raise NotImplementedError


# Bài 6. Sinh văn bản tham lam (greedy) với mô hình bigram: mỗi bước chọn token có P lớn nhất.
def sinh_tham_lam(P, bat_dau, so_token):
    """Trả về list token, bắt đầu bằng bat_dau, dài 1 + so_token (dừng sớm nếu token cuối không có trong P)."""
    raise NotImplementedError


# ------------------------- Phần kiểm tra (không cần sửa) -------------------------
def _t1(ns):
    f = ns["bpe_mot_buoc"]
    cap, moi = f(list("low lower"))
    assert cap == ("l", "o"), f"cặp nhiều nhất phải là ('l','o'), bạn ra {cap}"
    assert moi == ["lo", "w", " ", "lo", "w", "e", "r"], f"sau khi gộp sai: {moi}"
    cap, moi = f(list("aaa"))
    assert cap == ("a", "a") and moi == ["aa", "a"], "với 'aaa', gộp từ trái: ['aa','a'] (không gộp chồng lấn)"


def _t2(ns):
    f = ns["embedding_bang_one_hot"]
    E = np.arange(12.0).reshape(4, 3)
    out = f(E, [2, 0, 2])
    assert np.allclose(out, E[[2, 0, 2]]), "kết quả phải bằng E[ids]"


def _t3(ns):
    f = ns["hoc_bigram"]
    P = f([["tôi", "học", "AI"], ["tôi", "học", "toán"], ["tôi", "đi", "học"]])
    assert np.isclose(P["tôi"]["học"], 2 / 3) and np.isclose(P["tôi"]["đi"], 1 / 3)
    assert np.isclose(P["học"]["AI"], 0.5) and np.isclose(P["học"]["toán"], 0.5)
    for a in P:
        assert np.isclose(sum(P[a].values()), 1), f"tổng P[{a}][·] phải bằng 1"


def _t4(ns):
    f = ns["ap_temperature"]
    z = np.array([2.0, 1.0, 0.1])
    assert np.allclose(f(z, 1.0), [0.659, 0.242, 0.0986], atol=1e-3), "T=1 phải bằng softmax thường"
    assert f(z, 0.01)[0] > 0.999, "T rất nhỏ: gần như chắc chắn chọn token lớn nhất"
    assert np.allclose(f(z, 1000.0), 1 / 3, atol=1e-3), "T rất lớn: gần như đều nhau"


def _t5(ns):
    f = ns["top_p"]
    p = np.array([0.15, 0.5, 0.05, 0.3])
    assert np.allclose(f(p, 0.8), [0, 0.625, 0, 0.375]), "p=0.8: giữ 0.5 và 0.3 (tổng 0.8), chia lại"
    assert np.allclose(f(p, 0.85), [0.15 / 0.95, 0.5 / 0.95, 0, 0.3 / 0.95]), "p=0.85: phải giữ thêm 0.15"


def _t6(ns):
    f = ns["sinh_tham_lam"]
    P = {"a": {"b": 0.9, "c": 0.1}, "b": {"a": 0.6, "c": 0.4}, "c": {"a": 1.0}}
    assert f(P, "a", 4) == ["a", "b", "a", "b", "a"]
    assert f({"x": {"y": 1.0}}, "x", 5) == ["x", "y"], "token 'y' không có trong P thì dừng"


BAI = [
    ("Bài 1: một bước BPE", _t1),
    ("Bài 2: embedding = one-hot @ E", _t2),
    ("Bài 3: mô hình bigram", _t3),
    ("Bài 4: temperature", _t4),
    ("Bài 5: top-p", _t5),
    ("Bài 6: sinh tham lam", _t6),
]

if __name__ == "__main__":
    chay(BAI, globals(), TEN_CHANG)
