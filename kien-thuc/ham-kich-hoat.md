# Hàm kích hoạt (activation function)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 4/81** · Chặng 1: Toán nền · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Softmax](softmax.md) · Bài tiếp: [Mạng nơ-ron](mang-no-ron.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Hàm kích hoạt là một phép biến đổi "bẻ cong" (phi tuyến) đặt giữa các phép nhân ma trận; thiếu nó, chồng bao nhiêu lớp thì mạng vẫn chỉ tương đương một phép nhân ma trận duy nhất.

**Cần biết trước:** [Ma trận](ma-tran.md)
**Liên quan:** [Mạng nơ-ron](mang-no-ron.md) · [FFN và SwiGLU](ffn-swiglu.md) · [Softmax](softmax.md)

---

## 1. Vì sao cần phi tuyến

Nhân liên tiếp hai ma trận $W_2 (W_1 x)$ thì bằng nhân một ma trận $(W_2 W_1) x$. Như vậy 100 lớp tuyến tính cũng chỉ mạnh bằng 1 lớp. Chèn một hàm phi tuyến $f$ ở giữa, $W_2\, f(W_1 x)$, thì mạng mới biểu diễn được những quan hệ phức tạp: đường cong, điều kiện "nếu… thì…".

## 2. Các hàm hay gặp

| Hàm | Công thức | Hình dạng | Dùng ở đâu trong V4.1 |
|---|---|---|---|
| **ReLU** | $\max(0, x)$ | cắt bỏ phần âm | Điểm số của [Indexer](indexer.md) |
| **Sigmoid** σ | $\dfrac{1}{1+e^{-x}}$ | chữ S, ra (0, 1) | Cổng của [Engram](engram.md); hệ số A, C của [mHC](mhc.md) |
| **SiLU / Swish** | $x \cdot \sigma(x)$ | giống ReLU nhưng mượt, hơi âm gần 0 | Trong [SwiGLU](ffn-swiglu.md) của mọi expert |
| **GELU** | $x \cdot \Phi(x)$ | gần giống SiLU | MLP chiếu ảnh (`Aligner`) |
| **Softplus** | $\ln(1+e^{x})$ | ReLU mượt, luôn dương | Bộ định tuyến [MoE](moe.md): $\sqrt{\text{softplus}(x)}$ |
| **tanh** | $\dfrac{e^x-e^{-x}}{e^x+e^{-x}}$ | chữ S, ra (−1, 1) | (không dùng trực tiếp) |

### Ví dụ có số

| x | ReLU | Sigmoid | SiLU | Softplus |
|---|---|---|---|---|
| −2 | 0 | 0,119 | −0,238 | 0,127 |
| 0 | 0 | 0,5 | 0 | 0,693 |
| 2 | 2 | 0,881 | 1,762 | 2,127 |

## 3. Sigmoid như một "cổng"

Vì sigmoid luôn nằm giữa 0 và 1, nó rất hợp để làm **cổng** (gate): nhân một tín hiệu với σ(·) nghĩa là cho nó qua nhiều hay ít. Engram dùng $\sigma(\text{sign}(s)\sqrt{|s|})$: lấy căn bậc hai có dấu trước khi đưa vào sigmoid, để cổng không quá nhạy khi điểm $s$ lớn.

## 4. Kẹp giá trị (clamping)

Hàm SiLU không bị chặn trên, nên giá trị có thể rất lớn, gây khó khăn khi lưu bằng [FP8/FP4](luong-tu-hoa.md). DeepSeek-V4.1 **kẹp** (clamp) đầu vào của SwiGLU ở ngưỡng 10 (`swiglu_limit = 10`), một kỹ thuật bài báo ghi là học theo OpenAI (2025).

## 5. Softmax có phải hàm kích hoạt không?

Softmax biến cả một vector thành phân phối xác suất, nên thường được xếp riêng. Xem [Softmax](softmax.md).

## Xem thêm

- [FFN và SwiGLU](ffn-swiglu.md)
- [Mạng nơ-ron](mang-no-ron.md)
- [Softmax](softmax.md)

## Nguồn

- Hendrycks & Gimpel (2016), *Gaussian Error Linear Units (GELUs)*: https://arxiv.org/abs/1606.08415
- Ramachandran và cộng sự (2017), *Searching for Activation Functions* (Swish/SiLU): https://arxiv.org/abs/1710.05941
- Shazeer (2020), *GLU Variants Improve Transformer*: https://arxiv.org/abs/2002.05202

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 1: Toán nền**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-1--toán-nền).

### ➡️ Bài tiếp theo (5/81): [Mạng nơ-ron](mang-no-ron.md)

⬅️ Bài trước: [Softmax](softmax.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
