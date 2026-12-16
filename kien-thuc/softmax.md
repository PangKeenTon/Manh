# Softmax

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 3/81** · Chặng 1: Toán nền · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Ma trận](ma-tran.md) · Bài tiếp: [Hàm kích hoạt](ham-kich-hoat.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Softmax biến một dãy điểm số bất kỳ (âm, dương, to, nhỏ) thành các tỉ lệ dương cộng lại bằng 1, tức một phân phối xác suất, trong đó điểm cao được khuếch đại.

**Cần biết trước:** [Vector](vector.md)
**Trang này là nền cho:** [Attention](attention.md) · [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md) · [Lấy mẫu](lay-mau.md) · [Nén KV](nen-kv.md)

---

## 1. Công thức

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j} e^{x_j}}$$

1. Lấy $e$ mũ từng điểm, để mọi số đều dương; điểm cao thì lớn hơn rất nhiều.
2. Chia cho tổng, để chúng cộng lại bằng 1.

## 2. Ví dụ có số

Điểm `x = [2.0, 1.0, 0.1]`:

```
e^2.0 = 7.389
e^1.0 = 2.718
e^0.1 = 1.105
tổng  = 11.212

softmax = [7.389/11.212, 2.718/11.212, 1.105/11.212]
        = [0.659, 0.242, 0.099]   (cộng lại = 1)
```

Chú ý: điểm 2.0 chỉ gấp đôi điểm 1.0, nhưng xác suất gấp **2,7 lần** (= e¹). Softmax làm nổi bật người dẫn đầu.

## 3. Tính chất quan trọng

- **Cộng thêm một hằng số vào mọi điểm không làm đổi kết quả:** softmax(x + c) = softmax(x). Nhờ vậy khi tính trên máy người ta trừ đi giá trị lớn nhất trước, để $e^x$ không tràn số (xem [FlashAttention](flash-attention.md)).
- **Chia cho nhiệt độ T:** softmax(x / T). T nhỏ thì phân phối "nhọn" (gần như chỉ chọn người dẫn đầu); T lớn thì "phẳng" (các lựa chọn gần ngang nhau). Xem [Lấy mẫu](lay-mau.md).
- **Điểm = −∞ cho xác suất 0.** Đây là cách "che" (mask) những vị trí không được nhìn, ví dụ token tương lai trong [attention nhân quả](attention.md), hoặc vị trí nằm ngoài danh sách ứng viên của [indexer phân cấp](hierarchical-sparse-indexer.md).

## 4. Softmax xuất hiện ở đâu trong DeepSeek-V4.1

| Nơi | Vai trò | Code |
|---|---|---|
| [Attention](attention.md) | Đổi điểm Q·K thành trọng số để trộn V | `sparse_attn_kernel` trong [`kernel.py`](../DeepSeek-V4.1-Flash/inference/kernel.py#L311) |
| Đầu ra mô hình | Đổi logits thành xác suất của 129.280 token | `sample()` trong [`model.py`](../DeepSeek-V4.1-Flash/inference/model.py#L1288) |
| [Nén KV](nen-kv.md) | Trọng số để gộp 2 token thành 1 mục | `score.softmax(dim=2)` trong [`Compressor`](../DeepSeek-V4.1-Flash/inference/model.py#L475) |
| [mHC](mhc.md) | Bước đầu của Sinkhorn cho ma trận trộn B | `hc_split_sinkhorn_kernel` |

Ngược lại, **bộ định tuyến MoE của V4.1 không dùng softmax** mà dùng $\sqrt{\text{softplus}(x)}$ (xem [MoE](moe.md)); và [indexer](indexer.md) dùng ReLU chứ không softmax, để tính nhanh.

## 5. Biến thể: softmax với "sink"

Attention của V4.1 thêm một số hạng học được vào mẫu số:

$$o = \frac{\sum_j e^{s_j} v_j}{\sum_j e^{s_j} + e^{\text{sink}}}$$

Khi đó tổng trọng số **nhỏ hơn 1**, cho phép một head "không chú ý vào đâu cả". Xem [Attention sink](attention-sink.md).

## Xem thêm

- [Attention](attention.md)
- [Lấy mẫu và nhiệt độ](lay-mau.md)
- [Hàm mất mát cross-entropy](ham-mat-mat.md): luôn đi kèm softmax khi huấn luyện.

## Nguồn

- Goodfellow, Bengio, Courville (2016), *Deep Learning*, mục 6.2.2.3 (softmax units): https://www.deeplearningbook.org/

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (4/81): [Hàm kích hoạt](ham-kich-hoat.md)

⬅️ Bài trước: [Ma trận](ma-tran.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
