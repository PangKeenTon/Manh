# Cân bằng tải chuyên gia (load balancing)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 33/81** · Chặng 6: Mixture of Experts · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [MoE](moe.md) · Bài tiếp: [Sliding window attention](sliding-window-attention.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Nếu bộ định tuyến MoE dồn token vào vài chuyên gia "được ưa thích", những chuyên gia đó quá tải còn số khác bỏ phí. DeepSeek giải quyết bằng một **bias điều chỉnh**: chuyên gia nào bận quá thì bias giảm, rảnh quá thì bias tăng, mà không cần thêm hàm mất mát phụ.

**Cần biết trước:** [MoE](moe.md) · [Hàm mất mát](ham-mat-mat.md)

---

## 1. Vì sao mất cân bằng là vấn đề

- **Phần cứng:** chuyên gia nằm trên nhiều GPU. Một GPU giữ chuyên gia "hot" phải xử lý gấp 5 lần, các GPU khác ngồi chờ.
- **Học tập:** chuyên gia ít được chọn thì ít được học, càng kém, càng ít được chọn (vòng lặp sụp đổ, *routing collapse*).

## 2. Cách cũ: hàm mất mát phụ (auxiliary loss)

Cộng thêm vào loss một số hạng phạt khi tải không đều, ví dụ (Switch Transformer):

$$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i$$

($f_i$: tỉ lệ token đi tới chuyên gia $i$; $P_i$: xác suất định tuyến trung bình.) Nhược điểm: gradient của số hạng này **xung đột** với mục tiêu chính, làm mô hình kém đi. $\alpha$ lớn thì cân bằng nhưng kém; $\alpha$ nhỏ thì tốt hơn nhưng lệch tải.

## 3. Cách của DeepSeek (từ V3): không cần loss phụ

Mỗi chuyên gia có bias $b_i$, **chỉ cộng khi chọn top-k**:

$$\mathcal{K} = \text{TopK}(s_i + b_i), \qquad g_i \propto s_i \;(\text{không có } b_i)$$

Sau mỗi bước huấn luyện:

$$b_i \leftarrow b_i + u \cdot \text{sign}(\bar{c} - c_i)$$

- $c_i$: số token chuyên gia $i$ nhận trong bước vừa rồi; $\bar c$: mức trung bình.
- $u$: tốc độ cập nhật (V4.1: **0,001**).
- Quá tải ($c_i > \bar c$) thì $b_i$ giảm, ít được chọn hơn; ngược lại thì tăng.

Vì $b_i$ không nằm trong công thức trọng số và không do gradient học, nó **không làm nhiễu** mục tiêu chính.

### Ví dụ

```
Bước t:   tải c = [500, 100, 300, 300],  c̄ = 300
          b ← b + 0.001 × sign(c̄ − c) = b + [−0.001, +0.001, 0, 0]
```

Lặp lại hàng nghìn bước, tải dần cân bằng.

## 4. Mở rộng trong V4.1: bias riêng theo loại token

Token ảnh và token văn bản có phân bố khác nhau. Nếu chỉ cân bằng tổng tải, có thể xảy ra trường hợp tổng thì đều nhưng ảnh dồn hết vào 10 chuyên gia. V4.1 dùng **hai bộ bias** (`bias` và `bias_vl`), mỗi bộ được cập nhật theo tải của riêng loại token đó.

Ngoài ra V4.1 vẫn giữ một **loss cân bằng theo chuỗi** rất nhỏ (trọng số 0,0001) để tránh lệch cực đoan trong một chuỗi.

## 5. Trong code

Lúc suy luận, bias đã cố định. [`Gate.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L811):

```python
bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
indices = (scores + bias).topk(self.topk, dim=-1)[1]
weights = scores.gather(1, indices)      # không cộng bias
```

Bước cập nhật bias chỉ có khi huấn luyện, không có trong code suy luận.

## Xem thêm

- [MoE](moe.md) · [Tiền huấn luyện](tien-huan-luyen.md)

## Nguồn

- Wang và cộng sự (2024), *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*: https://arxiv.org/abs/2408.15664
- DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*: https://arxiv.org/abs/2412.19437
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.1.1 và 4.2.2.

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 6: Mixture of Experts**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-6--mixture-of-experts).

### ➡️ Bài tiếp theo (34/81): [Sliding window attention](sliding-window-attention.md)

⬅️ Bài trước: [MoE](moe.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
