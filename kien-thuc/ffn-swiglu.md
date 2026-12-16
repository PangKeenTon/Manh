# FFN và SwiGLU

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 18/81** · Chặng 4: Transformer · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [RMSNorm](rmsnorm.md) · Bài tiếp: [RoPE](rope.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** FFN (feed-forward network) là khối xử lý riêng từng token trong mỗi lớp Transformer: phóng vector lên một không gian rộng hơn, đi qua hàm phi tuyến, rồi thu về. SwiGLU là biến thể có thêm một nhánh "cổng".

**Cần biết trước:** [Ma trận](ma-tran.md) · [Hàm kích hoạt](ham-kich-hoat.md)
**Trang này là nền cho:** [MoE](moe.md)

---

## 1. FFN cổ điển

$$\text{FFN}(x) = W_2\, \text{ReLU}(W_1 x)$$

$W_1$ phóng từ d lên khoảng 4d chiều, $W_2$ thu về d. Attention trộn thông tin **giữa** các token; FFN biến đổi **trong** từng token. Nhiều nghiên cứu cho thấy phần lớn "kiến thức sự kiện" của mô hình được lưu trong các FFN.

## 2. SwiGLU

$$\text{SwiGLU}(x) = W_2\big(\text{SiLU}(W_1 x) \odot W_3 x\big)$$

- $W_1 x$ đi qua SiLU, gọi là nhánh **cổng** (gate).
- $W_3 x$ là nhánh **giá trị** (up).
- Nhân từng phần tử (⊙): cổng quyết định mỗi chiều của nhánh giá trị được cho qua bao nhiêu.

SwiGLU có 3 ma trận thay vì 2 nhưng cho chất lượng tốt hơn với cùng chi phí, nên hầu hết mô hình mới dùng nó.

## 3. SwiGLU có kẹp trong DeepSeek-V4.1

```python
gate = self.w1(x).float()
up   = self.w3(x).float()
up   = torch.clamp(up,   min=-10, max=10)   # kẹp hai phía
gate = torch.clamp(gate, max=10)            # chỉ kẹp phía trên
x = F.silu(gate) * up
return self.w2(x)
```

([`Expert.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L843)) Kẹp ở ngưỡng 10 (`swiglu_limit`) giữ giá trị trong phạm vi an toàn cho phép tính [FP8/FP4](luong-tu-hoa.md). Bài báo ghi kỹ thuật này theo OpenAI (2025).

## 4. Từ FFN tới MoE

Trong V4.1, mỗi lớp không có một FFN to mà có **385 FFN nhỏ** (384 expert định tuyến + 1 expert dùng chung), mỗi cái là một SwiGLU với chiều trung gian **2304**. Mỗi token chỉ đi qua 6 + 1 cái. Xem [MoE](moe.md).

Tính nhanh số tham số một expert: 3 ma trận × 5120 × 2304 ≈ **35,4 triệu**. Với 385 expert × 40 lớp ≈ 545 tỷ, chiếm phần lớn trong 552 tỷ tham số của mô hình.

## Xem thêm

- [MoE](moe.md) · [Hàm kích hoạt](ham-kich-hoat.md)

## Nguồn

- Shazeer (2020), *GLU Variants Improve Transformer*: https://arxiv.org/abs/2002.05202
- Geva và cộng sự (2021), *Transformer Feed-Forward Layers Are Key-Value Memories*: https://arxiv.org/abs/2012.14913

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (19/81): [RoPE](rope.md)

⬅️ Bài trước: [RMSNorm](rmsnorm.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
