# QAT: huấn luyện có tính đến lượng tử hoá

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 29/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Lượng tử hóa](luong-tu-hoa.md) · Bài tiếp: [Song song hóa](song-song-hoa.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Thay vì huấn luyện bằng số chính xác rồi mới làm tròn xuống 4 bit (dễ hỏng), QAT cho mô hình "nếm" sai số làm tròn ngay trong lúc huấn luyện, để nó học cách chịu được sai số đó.

**Cần biết trước:** [Lượng tử hoá](luong-tu-hoa.md) · [Gradient descent](gradient-descent.md)

---

## 1. Hai cách lượng tử hoá

| Cách | Làm gì | Ưu / nhược |
|---|---|---|
| **PTQ** (sau huấn luyện) | Huấn luyện xong mới làm tròn | Nhanh, nhưng với 4 bit thường giảm chất lượng rõ rệt |
| **QAT** (trong huấn luyện) | Lượng tử hoá giả (fake quantization) ngay trong lan truyền tiến | Tốn công huấn luyện, nhưng chất lượng gần như giữ nguyên |

## 2. Cách làm

Trong lan truyền tiến: $x \to \text{giải\_lượng\_tử}(\text{lượng\_tử}(x))$, nên mô hình thấy đúng giá trị đã bị làm tròn.

Vấn đề: phép làm tròn có đạo hàm bằng 0 ở gần như mọi nơi, nên gradient không đi qua được. Mẹo phổ biến là **Straight-Through Estimator (STE)**: khi lan truyền ngược, coi phép làm tròn như hàm đồng nhất (đạo hàm = 1).

## 3. QAT trong DeepSeek

- **V4:** QAT cho Query và Key của [indexer](indexer.md) ở FP4.
- **V4.1:** mở rộng QAT sang **KV chính** (FP4), áp dụng trong **hậu huấn luyện**. Phần không xoay và phần xoay [RoPE](rope.md) dùng cùng định dạng; lượng tử hoá sau RoPE.

Bài báo cho biết dùng KV cache FP4 trong huấn luyện chỉ làm chất lượng giảm "không đáng kể" (marginal).

Code suy luận mô phỏng đúng việc này: `fp4_act_quant(..., inplace=True)` lượng tử rồi khôi phục ngay, để đầu vào của attention giống hệt lúc huấn luyện.

## 4. Một dạng "huấn luyện có ý thức" khác trong bài

Ý tưởng "huấn luyện giống hệt lúc chạy thật" còn xuất hiện ở hai chỗ khác:

- [Indexer phân cấp](hierarchical-sparse-indexer.md): giới hạn danh sách ứng viên được áp dụng giống hệt khi huấn luyện và khi chạy.
- [SWA Bounded Replay](swa-bounded-replay.md): việc tái tạo gần đúng SWA KV được **mô phỏng trong hậu huấn luyện**, để mô hình thích nghi.

## Nguồn

- Jacob và cộng sự (2018), *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*: https://arxiv.org/abs/1712.05877
- Bengio, Léonard, Courville (2013), *Estimating or Propagating Gradients Through Stochastic Neurons* (STE): https://arxiv.org/abs/1308.3432
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.4.4.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (30/81): [Song song hóa](song-song-hoa.md)

⬅️ Bài trước: [Lượng tử hóa](luong-tu-hoa.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
