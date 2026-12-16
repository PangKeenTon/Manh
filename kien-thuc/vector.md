# Vector và tích vô hướng

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 1/81** · Chặng 1: Toán nền · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Đây là bài đầu tiên · Bài tiếp: [Ma trận](ma-tran.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Vector là một dãy số có thứ tự; trong AI, mọi thứ (từ, ảnh, ý nghĩa) đều được biểu diễn bằng vector, và tích vô hướng là cách đo hai vector "giống nhau" đến đâu.

**Cần biết trước:** không cần gì, chỉ cần biết cộng và nhân.
**Trang này là nền cho:** [Ma trận](ma-tran.md) · [Embedding](embedding.md) · [Attention](attention.md)

---

## 1. Vector là gì

Vector là một danh sách các con số được xếp theo thứ tự cố định:

```
v = [0.9, 0.8, 0.1]
```

- **Số chiều** (dimension) là số phần tử: vector trên có **3 chiều**.
- Mỗi vị trí mang một ý nghĩa nhất quán. Ví dụ ta tự quy ước: vị trí 1 = "mức độ hoàng gia", vị trí 2 = "mức độ là người", vị trí 3 = "mức độ là trái cây".

Trong mô hình ngôn ngữ, vector thường có hàng nghìn chiều. DeepSeek-V4.1 dùng vector **5120 chiều** cho trạng thái ẩn của mỗi token (tham số `dim` trong [`config.json`](../DeepSeek-V4.1-Flash/inference/config.json)). Khác với ví dụ trên, ý nghĩa của từng chiều **không do người đặt** mà mô hình tự học, và thường không diễn giải được bằng lời.

### Hình dung bằng hình học

Vector 2 chiều `[3, 4]` là một mũi tên từ gốc toạ độ tới điểm (3, 4). Vector có:

- **Độ dài** (chuẩn L2, norm): $\|v\| = \sqrt{v_1^2 + v_2^2 + \dots}$. Với `[3, 4]`: $\sqrt{9+16} = 5$.
- **Hướng**: mũi tên chỉ về đâu.

Với 5120 chiều ta không vẽ được, nhưng mọi công thức vẫn y hệt.

## 2. Các phép toán cơ bản

| Phép | Cách làm | Ví dụ |
|---|---|---|
| Cộng | cộng từng vị trí | `[1,2] + [3,4] = [4,6]` |
| Nhân với một số | nhân mọi vị trí | `2 × [1,2] = [2,4]` |
| Nhân từng phần tử (Hadamard, ký hiệu ⊙) | nhân từng cặp vị trí | `[1,2] ⊙ [3,4] = [3,8]` |
| Tích vô hướng (·) | nhân từng cặp rồi **cộng lại** → ra **một số** | `[1,2] · [3,4] = 3 + 8 = 11` |

## 3. Tích vô hướng (dot product): phép toán quan trọng nhất

$$a \cdot b = \sum_{i=1}^{d} a_i b_i$$

Ý nghĩa hình học:

$$a \cdot b = \|a\| \, \|b\| \cos\theta$$

với θ là góc giữa hai vector. Vì vậy:

- Cùng hướng (θ = 0°, cos = 1) → tích **lớn và dương** → "giống nhau".
- Vuông góc (θ = 90°, cos = 0) → tích **bằng 0** → "không liên quan".
- Ngược hướng (θ = 180°, cos = −1) → tích **âm** → "trái ngược".

### Ví dụ có số

```
vua   = [0.9, 0.8, 0.1]
hoàng = [0.9, 0.7, 0.2]
táo   = [0.1, 0.0, 0.9]

vua · hoàng = 0.9×0.9 + 0.8×0.7 + 0.1×0.2 = 0.81 + 0.56 + 0.02 = 1.39   ← giống
vua · táo   = 0.9×0.1 + 0.8×0.0 + 0.1×0.9 = 0.09 + 0.00 + 0.09 = 0.18   ← khác
```

### Độ tương đồng cosine

Tích vô hướng bị ảnh hưởng bởi độ dài: một vector rất dài sẽ có tích lớn với mọi thứ. Để chỉ so **hướng**, người ta chia cho độ dài:

$$\cos\theta = \frac{a \cdot b}{\|a\|\,\|b\|}$$

Giá trị nằm trong [−1, 1]. Đây là lý do nhiều mô hình **chuẩn hoá** vector trước khi so sánh (xem [RMSNorm](rmsnorm.md)). Cổng của [Engram](engram.md) trong V4.1 dùng đúng ý tưởng này: chuẩn hoá cả hai vector rồi mới lấy tích vô hướng.

## 4. Vì sao AI dùng vector

1. **Máy tính chỉ làm việc với số.** Chữ, ảnh, âm thanh đều phải đổi thành số.
2. **Khoảng cách có ý nghĩa.** Hai từ nghĩa gần nhau thì vector gần nhau; nhờ vậy mô hình "khái quát hoá" được: học về "mèo" giúp hiểu thêm về "hổ".
3. **GPU tính vector cực nhanh.** Hàng nghìn phép nhân, cộng chạy song song cùng lúc.

## 5. Trong DeepSeek-V4.1

| Vector | Số chiều | Ở đâu |
|---|---|---|
| Trạng thái ẩn của mỗi token | 5120 | `dim` |
| Mỗi mục KV (dùng chung cho K và V) | 512 | `head_dim`, xem [MLA](mha-gqa-mla.md) |
| Query/Key của indexer | 128 | `index_head_dim`, xem [Indexer](indexer.md) |
| Luồng residual của mHC | 4 × 5120 | `hc_mult`, xem [mHC](mhc.md) |

Phép tích vô hướng xuất hiện ở mọi lần tính điểm attention: `torch.einsum("bshd,btd->bsht", q, index_k)` trong [`Indexer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L557) chính là tích vô hướng giữa mỗi query và mỗi key.

## Hiểu lầm thường gặp

- *"Mỗi chiều có một nghĩa rõ ràng."* Không. Nghĩa thường được "rải" trên nhiều chiều cùng lúc.
- *"Vector càng nhiều chiều càng tốt."* Nhiều chiều thì biểu diễn được nhiều hơn nhưng tốn bộ nhớ và tính toán hơn; đây là một sự đánh đổi.

## Xem thêm

- [Ma trận và phép nhân ma trận](ma-tran.md): biến vector này thành vector khác.
- [Embedding](embedding.md): bảng tra từ → vector.
- [Attention](attention.md): dùng tích vô hướng để quyết định token nào "nhìn" token nào.

## Nguồn

- 3Blue1Brown, *Essence of linear algebra* (loạt video), chương về vector và tích vô hướng: https://www.3blue1brown.com/topics/linear-algebra
- Mikolov và cộng sự (2013), *Efficient Estimation of Word Representations in Vector Space* (word2vec): https://arxiv.org/abs/1301.3781

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (2/81): [Ma trận](ma-tran.md)

🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
