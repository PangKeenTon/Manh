# Hàm băm (hashing)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 57/81** · Chặng 10: Engram: bộ nhớ tra bảng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Muon](muon.md) · Bài tiếp: [Giới thiệu bài báo Engram](https://github.com/PangKeenTon/hoc-engram/blob/main/README.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Hàm băm biến một dữ liệu bất kỳ (ở đây là một cụm token) thành một số nguyên trong khoảng cố định, nhanh và luôn cho cùng kết quả với cùng đầu vào. Nhờ đó ta có thể dùng một "bảng tủ đựng đồ" cố định để chứa thông tin về hàng tỷ cụm từ khác nhau.

**Là nền cho:** [Engram](engram.md)
**Liên quan:** [Embedding](embedding.md)

---

## 1. Ý tưởng

Số cụm 3 token có thể có: $99.092^3 \approx 10^{15}$, không thể làm bảng với chừng ấy dòng. Hàm băm "gấp" không gian khổng lồ này vào $p$ ô (ví dụ $p \approx 16$ triệu):

$$\text{hash}(\text{cụm}) \in \{0, 1, \dots, p-1\}$$

Hầu hết cụm có thể có không bao giờ xuất hiện. Chỉ những cụm thật sự xuất hiện mới chiếm ô.

## 2. Hàm băm nhân–XOR (dùng trong Engram)

$$h = \big((t_0 \cdot m_0) \oplus (t_1 \cdot m_1) \oplus \dots\big) \bmod p$$

- $t_0$ là token **hiện tại**, $t_1$ là token ngay trước nó, v.v.
- Nhân với hệ số **lẻ** lớn $m_k$ để "trộn" các bit; mỗi vị trí trong cụm có $m_k$ riêng, nên "A B" và "B A" cho kết quả khác.
- XOR (⊕) kết hợp nhanh, không tràn số.
- Lấy dư cho **số nguyên tố** $p$: số nguyên tố giúp phân bố đều hơn, vì không có ước chung với các mẫu lặp trong dữ liệu.

### Ví dụ nhỏ

```
t = (5, 9),  m = (3, 7),  p = 11
5×3 = 15 = 0b01111
9×7 = 63 = 0b111111
15 XOR 63 = 0b110000 = 48
48 mod 11 = 4   →  ô số 4
```

## 3. Va chạm (collision)

Hai cụm khác nhau có thể vào **cùng ô**. Engram giảm tác hại bằng hai cách:

1. **Nhiều head:** mỗi cụm được băm bằng 8 hàm khác nhau (8 số nguyên tố khác nhau) vào 8 bảng. Nếu xác suất đụng ở một head là $q$, xác suất đụng cùng một cụm khác ở **cả** 8 head là khoảng $q^8$, rất nhỏ. Vector cuối ghép 8 phần, nên vẫn khác nhau.
2. **Cổng ngữ cảnh:** nếu thông tin tra được không khớp ngữ cảnh, cổng đóng (xem [Engram](engram.md)).

## 4. Tính chất quan trọng cho hệ thống

**Tất định:** chỉ số chỉ phụ thuộc vào token, không phụ thuộc trạng thái mô hình. Có thể tính **trước** và tải trước dữ liệu từ bộ nhớ chậm (RAM CPU) lên GPU, che giấu độ trễ.

## Xem thêm

- [Engram](engram.md)

## Nguồn

- Weinberger và cộng sự (2009), *Feature Hashing for Large Scale Multitask Learning*: https://arxiv.org/abs/0902.2206
- Cheng và cộng sự (2026), *Engram*, arXiv:2601.07372.
- Code: [`compute_hash_multipliers`](../DeepSeek-V4.1-Flash/inference/engram.py#L64), [`NgramHashState`](../DeepSeek-V4.1-Flash/inference/engram.py#L129).

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (58/81): [Giới thiệu bài báo Engram](https://github.com/PangKeenTon/hoc-engram/blob/main/README.md)

⬅️ Bài trước: [Muon](muon.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
