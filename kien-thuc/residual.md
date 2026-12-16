# Kết nối residual (đường tắt)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 16/81** · Chặng 4: Transformer · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Attention](attention.md) · Bài tiếp: [RMSNorm](rmsnorm.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Thay vì để mỗi khối thay thế hoàn toàn dữ liệu, ta cộng đầu ra của khối vào đầu vào của nó (`x = x + F(x)`); nhờ "đường tắt" này thông tin và gradient chảy xuyên qua hàng trăm lớp mà không bị mất.

**Cần biết trước:** [Mạng nơ-ron](mang-no-ron.md) · [Gradient descent](gradient-descent.md)
**Trang này là nền cho:** [mHC](mhc.md) · [Transformer](transformer.md)

---

## 1. Vấn đề của mạng sâu

Xếp nhiều lớp $x \to F_1 \to F_2 \to \dots$ thì khi lan truyền ngược, gradient bị nhân qua từng lớp. Nếu mỗi lớp làm gradient nhỏ đi một chút, qua 100 lớp nó gần bằng 0 (**tiêu biến gradient**), và các lớp đầu không học được gì.

## 2. Giải pháp

$$x_{l+1} = x_l + F_l(x_l)$$

- Nếu khối $F$ chưa học được gì hữu ích, nó chỉ cần cho ra 0, khi đó $x$ đi thẳng qua.
- Đạo hàm có thành phần **+1** từ đường tắt, nên gradient luôn có đường đi thẳng về các lớp đầu.

Kỹ thuật này đến từ ResNet (2015), giúp huấn luyện được mạng hơn 100 lớp, và nay có mặt trong mọi Transformer.

## 3. "Luồng residual" (residual stream)

Một cách nhìn hữu ích: có một "dòng sông" vector chảy từ embedding tới đầu ra. Mỗi khối attention và FFN **đọc** từ dòng sông và **cộng** thêm thông tin vào đó. Các khối giao tiếp với nhau thông qua dòng sông này.

## 4. Hyper-Connections: mở rộng dòng sông

Thay vì 1 luồng, giữ **n luồng song song** và học cách trộn chúng: khối đọc từ một tổ hợp các luồng, rồi ghi kết quả lại theo các trọng số học được. Đó là **Hyper-Connections (HC)**. DeepSeek dùng bản có ràng buộc gọi là **mHC** với n = 4, và V4.1 cải tiến tiếp thành **Single-Pass mHC**. Xem [mHC](mhc.md).

| | Residual thường | mHC (V4.1) |
|---|---|---|
| Số luồng | 1 | 4 |
| Công thức | $x + F(x)$ | $B X + C\,F(A X)$ |
| Trộn có học được không | không | có, phụ thuộc vào từng token |

## 5. Trong code DeepSeek-V4.1

```python
h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)   # nhân 1 luồng thành 4 bản sao
...
h = layer.hc_pre(h, pre_mix)                       # cuối cùng gộp 4 luồng về 1
logits = self.head(self.norm(h))
```

([`Transformer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L1261)) Phép cộng residual nằm trong `hc_post`.

## Xem thêm

- [mHC](mhc.md) · [RMSNorm](rmsnorm.md) · [Transformer](transformer.md)

## Nguồn

- He và cộng sự (2015), *Deep Residual Learning for Image Recognition* (ResNet): https://arxiv.org/abs/1512.03385
- Elhage và cộng sự (2021), *A Mathematical Framework for Transformer Circuits* (khái niệm residual stream): https://transformer-circuits.pub/2021/framework/index.html
- Zhu và cộng sự (2024), *Hyper-Connections*: https://arxiv.org/abs/2409.19606

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (17/81): [RMSNorm](rmsnorm.md)

⬅️ Bài trước: [Attention](attention.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
