# MoE (Mixture of Experts, hỗn hợp chuyên gia)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 32/81** · Chặng 6: Mixture of Experts · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Speculative decoding](speculative-decoding.md) · Bài tiếp: [Cân bằng tải](can-bang-tai.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Thay một khối FFN lớn bằng **nhiều FFN nhỏ** ("chuyên gia") và một "bộ định tuyến" chọn vài chuyên gia cho mỗi token. Mô hình có rất nhiều tham số (biết nhiều) nhưng mỗi token chỉ dùng một phần nhỏ (chạy nhanh).

**Cần biết trước:** [FFN và SwiGLU](ffn-swiglu.md) · [Softmax](softmax.md) · [Tham số](tham-so.md)
**Liên quan:** [Cân bằng tải](can-bang-tai.md) · [Song song hoá](song-song-hoa.md) · [Lượng tử hoá](luong-tu-hoa.md)

---

## 1. Hình ảnh trực quan

Một bệnh viện có 384 bác sĩ chuyên khoa và 1 bác sĩ đa khoa. Mỗi bệnh nhân (token):

- luôn gặp **bác sĩ đa khoa** (shared expert),
- được **lễ tân** (router/gate) gửi tới **6 chuyên khoa** phù hợp nhất,
- nhận kết luận là trung bình có trọng số ý kiến của các bác sĩ đã gặp.

Bệnh viện có rất nhiều kiến thức, nhưng mỗi bệnh nhân chỉ tốn thời gian của 7 bác sĩ.

## 2. Công thức

Với token có trạng thái ẩn $x$ (5120 chiều):

**Bước 1: điểm cho từng chuyên gia**

$$s_i = \text{score}\left(\frac{x \cdot e_i}{T}\right), \quad i = 1..384$$

trong đó $e_i$ là vector "chuyên môn" của chuyên gia $i$. DeepSeek-V4.1 dùng hàm `sqrtsoftplus`: $\text{score}(z) = \sqrt{\text{softplus}(z)} = \sqrt{\ln(1+e^z)}$. Các đời trước dùng softmax (V2) và sigmoid (V3).

**Bước 2: chọn top-6, cộng bias cân bằng**

$$\mathcal{K} = \text{TopK}_6(s_i + b_i)$$

$b_i$ là **bias cân bằng tải**: chỉ ảnh hưởng **việc chọn**, không ảnh hưởng trọng số (xem [Cân bằng tải](can-bang-tai.md)).

**Bước 3: trọng số**

$$g_i = \lambda \cdot \frac{s_i}{\sum_{j \in \mathcal{K}} s_j}, \quad i \in \mathcal{K}, \qquad \lambda = 1{,}5 \;(\texttt{route\_scale})$$

**Bước 4: đầu ra**

$$y = \text{FFN}_{\text{shared}}(x) + \sum_{i \in \mathcal{K}} g_i \cdot \text{FFN}_i(x)$$

Mỗi $\text{FFN}_i$ là một khối [SwiGLU](ffn-swiglu.md) với chiều trung gian 2304.

### Ví dụ với 4 chuyên gia, chọn 2

```
s = [0.9, 0.2, 0.7, 0.4]     b = [0, 0, -0.5, +0.3]
s + b = [0.9, 0.2, 0.2, 0.7] → chọn chuyên gia 1 và 4
g₁ = 1.5 × 0.9/(0.9+0.4) = 1.04   g₄ = 1.5 × 0.4/1.3 = 0.46   (dùng s gốc, không cộng b)
```

Chuyên gia 3 có điểm gốc cao (0,7) nhưng bị bias âm đẩy ra vì nó đang **quá tải**.

## 3. Mỗi token dùng bao nhiêu tham số

Mỗi chuyên gia có $3 \times 5120 \times 2304 \approx 35{,}4$ triệu tham số.

| | Số chuyên gia | Tham số mỗi lớp | × 40 lớp |
|---|---|---|---|
| Tổng | 385 | 13,6B | **≈ 545B** (phần lớn trong 552B) |
| Mỗi token dùng | 7 | 0,25B | ≈ 9,9B (cộng attention → ~16B khi decode) |

## 4. DeepSeekMoE: hai ý tưởng chính (từ 2024)

1. **Chuyên gia nhỏ và nhiều** (fine-grained): thay vì 16 chuyên gia lớn chọn 2, dùng 64+ chuyên gia nhỏ chọn 6–8. Số cách kết hợp tăng mạnh, chuyên môn hoá tốt hơn.
2. **Chuyên gia chung** (shared): kiến thức ai cũng cần (ngữ pháp…) đặt vào chuyên gia luôn chạy, để chuyên gia định tuyến không phải học lại.

| Đời | Chuyên gia định tuyến | Chọn | Chung |
|---|---|---|---|
| DeepSeekMoE 16B | 64 | 6 | 2 |
| V2 | 160 | 6 | 2 |
| V3 | 256 | 8 | 1 |
| **V4.1-Flash** | **384** | **6** | **1** |

## 5. Chi tiết riêng của V4.1

- **SwiGLU có kẹp (clamp)** ở ngưỡng 10 (`swiglu_limit`): nhánh "up" bị kẹp hai phía, nhánh "gate" chỉ kẹp phía trên, để giá trị kích hoạt FP8/FP4 không vượt phạm vi.
- Trọng số chuyên gia định tuyến lưu ở **FP4** (`expert_dtype: fp4`); chuyên gia chung không lượng tử hoá FP4.
- **Bias riêng cho token ảnh** (`bias_vl`): ảnh và văn bản có "khẩu vị" chuyên gia khác nhau, nên được cân bằng riêng.
- DSpark có MoE riêng: 128 chuyên gia, chọn 3.

## 6. Trong code

- [`Gate.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L811):
  ```python
  scores = linear(x.float(), self.weight.float()) / self.gate_temp
  scores = F.softplus(scores).sqrt()                         # sqrtsoftplus
  bias = torch.where(image_mask, self.bias_vl, self.bias)    # bias theo loại token
  indices = (scores + bias).topk(self.topk, dim=-1)[1]       # bias chỉ dùng để CHỌN
  weights = scores.gather(1, indices)                         # trọng số từ điểm GỐC
  weights /= weights.sum(dim=-1, keepdim=True)
  weights *= self.route_scale
  ```
- [`Expert.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L843): SwiGLU có kẹp.
- [`MoE.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L891): mỗi GPU giữ 384/số GPU chuyên gia, xử lý token được gửi tới chuyên gia của mình, rồi `all_reduce` để cộng kết quả. Bản sản xuất dùng [song song chuyên gia](song-song-hoa.md) với giao tiếp all-to-all.

## Hiểu lầm thường gặp

- **"Mỗi chuyên gia giỏi một chủ đề (toán, văn…)"** Không hẳn. Phân tích cho thấy chuyên môn hoá thường ở mức token/cú pháp, không gọn theo chủ đề như con người hình dung.
- **"MoE tiết kiệm bộ nhớ"** Không. Vẫn phải nạp **toàn bộ** chuyên gia vào bộ nhớ; MoE chỉ tiết kiệm **tính toán**.

## Xem thêm

- [Cân bằng tải](can-bang-tai.md) · [FFN và SwiGLU](ffn-swiglu.md) · [Song song hoá](song-song-hoa.md)

## Nguồn

- Shazeer và cộng sự (2017), *Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer*: https://arxiv.org/abs/1701.06538
- Dai và cộng sự (2024), *DeepSeekMoE*: https://arxiv.org/abs/2401.06066
- Fedus và cộng sự (2021), *Switch Transformers*: https://arxiv.org/abs/2101.03961
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.1.1 và 4.2.1.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (33/81): [Cân bằng tải](can-bang-tai.md)

⬅️ Bài trước: [Speculative decoding](speculative-decoding.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
