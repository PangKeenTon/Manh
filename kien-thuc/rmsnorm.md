# RMSNorm (chuẩn hoá)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 17/81** · Chặng 4: Transformer · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Residual](residual.md) · Bài tiếp: [FFN và SwiGLU](ffn-swiglu.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** RMSNorm chia một vector cho "độ lớn trung bình" (căn trung bình bình phương) của nó rồi nhân với các hệ số học được, để vector luôn có độ lớn ổn định trước khi vào mỗi khối.

**Cần biết trước:** [Vector](vector.md)
**Liên quan:** [Transformer](transformer.md) · [Lượng tử hoá](luong-tu-hoa.md) · [mHC](mhc.md)

---

## 1. Công thức

$$\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}, \qquad \text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot g$$

$g$ là vector trọng số học được (khởi tạo bằng 1), ε là số rất nhỏ để tránh chia cho 0.

### Ví dụ có số

```
x = [3, 4]
RMS = √((9 + 16)/2) = √12.5 = 3.536
x / RMS = [0.849, 1.131]   ← giờ RMS = 1
```

## 2. Vì sao cần

- Qua nhiều lớp, giá trị có thể phình to hoặc teo nhỏ, khiến huấn luyện mất ổn định.
- Chuẩn hoá đưa mọi vector về cùng thang đo trước mỗi khối.

**So với LayerNorm:** LayerNorm còn trừ đi giá trị trung bình và có thêm bias. RMSNorm bỏ hai bước đó, rẻ hơn mà chất lượng tương đương, nên được hầu hết mô hình mới dùng.

## 3. RMSNorm ở khắp nơi trong DeepSeek-V4.1

| Vị trí | Biến trong code |
|---|---|
| Trước attention, trước MoE (pre-norm) | `attn_norm`, `ffn_norm` |
| Sau khi nén Query xuống 1280 chiều | `q_norm` |
| Trên mỗi mục KV | `kv_norm` (KV gần), `Compressor.norm` (KV nén) |
| Trên indexer K | `k_norm` |
| Cuối mô hình | `self.norm` |
| Trong bộ mã hoá ảnh | `RMSNorm` trong `vision.py` |

Code: [`RMSNorm`](../DeepSeek-V4.1-Flash/inference/model.py#L281).

## 4. RMSNorm giúp lượng tử hoá FP4 an toàn

Mục 2.4.4 của bài báo dùng chính RMSNorm để lập luận rằng KV cache lưu được bằng [FP4](luong-tu-hoa.md) mà không cần thêm hệ số tỉ lệ toàn cục:

- Sau RMSNorm, vector 512 chiều có RMS ≈ 1, nên độ dài L2 ≈ $\sqrt{512}$.
- Trọng số norm lớn nhất học được ≈ 1, và [RoPE](rope.md) chỉ xoay nên không đổi độ dài.
- Vậy mọi phần tử có trị tuyệt đối không quá ≈ $\sqrt{512} \approx 22{,}6$; thực tế quan sát được khoảng 10.
- Định dạng FP4 + scale E4M3 biểu diễn được tới 448 × 6 = 2688, dư sức.

## 5. Gộp norm vào phép chiếu (mHC)

Trong bộ dự đoán hệ số của [mHC](mhc.md), trọng số norm $g$ được gộp sẵn vào ma trận chiếu, và phép chia cho RMS được làm **sau** phép chiếu:

```python
rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
mixes = F.linear(x, hc_fn) * rsqrt
```

Kết quả về toán học giống hệt, nhưng cho phép đọc dữ liệu một lần và tính cả hai việc, đây là chìa khoá của Single-Pass mHC.

## Xem thêm

- [Transformer](transformer.md) · [Lượng tử hoá](luong-tu-hoa.md) · [mHC](mhc.md)

## Nguồn

- Zhang & Sennrich (2019), *Root Mean Square Layer Normalization*: https://arxiv.org/abs/1910.07467
- Ba và cộng sự (2016), *Layer Normalization*: https://arxiv.org/abs/1607.06450
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.4.1 và 2.4.4.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (18/81): [FFN và SwiGLU](ffn-swiglu.md)

⬅️ Bài trước: [Residual](residual.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
