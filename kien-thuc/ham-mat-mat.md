# Hàm mất mát (loss) và cross-entropy

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 7/81** · Chặng 2: Mạng nơ-ron và huấn luyện · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Tham số](tham-so.md) · Bài tiếp: [Gradient descent](gradient-descent.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Hàm mất mát là một con số đo mô hình đoán sai đến mức nào; huấn luyện chính là làm con số này nhỏ dần. Với mô hình ngôn ngữ, hàm mất mát gần như luôn là cross-entropy của token đúng.

**Cần biết trước:** [Softmax](softmax.md) · [Mạng nơ-ron](mang-no-ron.md)
**Trang này là nền cho:** [Gradient descent](gradient-descent.md) · [Tiền huấn luyện](tien-huan-luyen.md) · [Chưng cất](chung-cat.md)

---

## 1. Ý tưởng

Mô hình đưa ra dự đoán; ta có đáp án đúng; hàm mất mát $\mathcal{L}$ cho ra một số **≥ 0**: bằng 0 nếu đoán hoàn hảo, càng lớn càng sai.

## 2. Cross-entropy cho bài toán đoán token tiếp theo

Mô hình cho ra phân phối xác suất $p$ trên toàn bộ từ vựng (sau [softmax](softmax.md)). Nếu token đúng là $y$:

$$\mathcal{L} = -\log p(y)$$

### Ví dụ có số

Câu "Hôm nay trời rất ___", đáp án là "đẹp".

| Mô hình gán cho "đẹp" | Loss = −ln p |
|---|---|
| 0,9 | 0,105 (tốt) |
| 0,5 | 0,693 |
| 0,1 | 2,303 |
| 0,01 | 4,605 (rất tệ) |

Loss phạt nặng khi mô hình **tự tin mà sai**. Loss của cả một câu là trung bình loss của từng vị trí.

## 3. Perplexity và bits-per-byte

- **Perplexity** = $e^{\text{loss trung bình}}$: "mô hình phân vân giữa khoảng bao nhiêu lựa chọn". Loss 0,693 ứng với perplexity 2, tức phân vân giữa 2 khả năng.
- **Bits-per-byte (BPB)**: loss đổi sang log cơ số 2 rồi chia cho số byte văn bản. Nhờ vậy các mô hình dùng tokenizer khác nhau vẫn so sánh công bằng được. Hình 6 trong bài báo V4.1 dùng BPB trên tập dữ liệu nội bộ: càng thấp càng tốt, và V4.1-Flash-Base thấp nhất.

## 4. Các loại "loss" khác trong bài báo V4.1

| Loss | Mục đích | Trang |
|---|---|---|
| Cross-entropy token tiếp theo | Học ngôn ngữ (chính) | trang này |
| Loss cân bằng cấp chuỗi (trọng số 0,0001) | Tránh một chuỗi dồn hết vào vài expert | [Cân bằng tải](can-bang-tai.md) |
| Loss tương phản sigmoid (SigLIP) | Dạy bộ mã hoá ảnh ghép ảnh với chú thích | [Vision Transformer](vision-transformer.md) |
| Phần thưởng (reward), không phải loss | Học tăng cường | [RL](hoc-tang-cuong.md) |
| KL giữa học trò và thầy | Chưng cất | [Chưng cất](chung-cat.md) |

## 5. Cross-entropy và KL divergence

Khi nhãn không phải một token duy nhất mà là cả một phân phối $q$ (ví dụ phân phối của mô hình thầy):

$$H(q, p) = -\sum_y q(y)\log p(y), \qquad \mathrm{KL}(q\,\|\,p) = \sum_y q(y)\log\frac{q(y)}{p(y)}$$

KL đo hai phân phối khác nhau bao nhiêu. "Full-vocabulary OPD" trong bài báo nghĩa là so khớp trên **toàn bộ** 129.280 token chứ không chỉ token được chọn. Xem [Chưng cất](chung-cat.md).

## Xem thêm

- [Gradient descent](gradient-descent.md): làm loss giảm như thế nào.
- [Đánh giá mô hình](danh-gia.md)

## Nguồn

- Goodfellow, Bengio, Courville (2016), *Deep Learning*, mục 5.5 và 6.2: https://www.deeplearningbook.org/
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 4.3 và Hình 6.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (8/81): [Gradient descent](gradient-descent.md)

⬅️ Bài trước: [Tham số](tham-so.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
