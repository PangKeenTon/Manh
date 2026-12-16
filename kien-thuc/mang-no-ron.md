# Mạng nơ-ron (neural network)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 5/81** · Chặng 2: Mạng nơ-ron và huấn luyện · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Hàm kích hoạt](ham-kich-hoat.md) · Bài tiếp: [Tham số](tham-so.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Mạng nơ-ron là một chuỗi các bước "nhân ma trận rồi bẻ cong", xếp chồng lên nhau; với đủ nhiều tham số và đủ dữ liệu, nó học được gần như bất kỳ quy luật nào biến đầu vào thành đầu ra.

**Cần biết trước:** [Ma trận](ma-tran.md) · [Hàm kích hoạt](ham-kich-hoat.md)
**Trang này là nền cho:** [Transformer](transformer.md) · [Huấn luyện bằng gradient descent](gradient-descent.md)

---

## 1. Một "nơ-ron"

Một nơ-ron nhận nhiều số đầu vào $x_1, \dots, x_n$, nhân mỗi số với một trọng số, cộng lại, cộng thêm bias, rồi đưa qua hàm kích hoạt:

$$y = f\left(\sum_i w_i x_i + b\right) = f(w \cdot x + b)$$

Tên gọi lấy cảm hứng (rất lỏng lẻo) từ tế bào thần kinh: nhận tín hiệu, cộng lại, "bắn" nếu đủ mạnh.

## 2. Một lớp = nhiều nơ-ron chạy song song

Đặt nhiều nơ-ron cạnh nhau, mỗi cái có trọng số riêng, thì toàn bộ lớp chính là một [phép nhân ma trận](ma-tran.md) rồi áp hàm kích hoạt:

$$h = f(Wx + b)$$

## 3. Nhiều lớp = mạng sâu (deep learning)

$$x \;\to\; f(W_1 x) \;\to\; f(W_2 h_1) \;\to\; \dots \;\to\; \text{đầu ra}$$

Các lớp đầu học đặc trưng đơn giản, các lớp sau ghép chúng thành khái niệm phức tạp hơn. "Deep" (sâu) chỉ có nghĩa là có nhiều lớp.

### Ví dụ: MLP 2 lớp

**MLP** (multilayer perceptron) là mạng đơn giản nhất: Linear → hàm kích hoạt → Linear. Trong DeepSeek-V4.1, bộ chiếu ảnh sang không gian ngôn ngữ là một MLP 2 lớp với GELU ([`Aligner`](../DeepSeek-V4.1-Flash/inference/vision.py#L106)):

```python
return self.w2(F.gelu(self.w1(x)))
```

Và mỗi expert của [MoE](moe.md) là một biến thể MLP gọi là [SwiGLU](ffn-swiglu.md).

## 4. Hai pha: lan truyền tiến và học

- **Lan truyền tiến** (forward pass): đưa đầu vào qua các lớp để ra đầu ra. Trong code PyTorch là hàm `forward`. Khi chỉ dùng mô hình (suy luận, inference) thì chỉ có pha này.
- **Học** (training): so đầu ra với đáp án bằng [hàm mất mát](ham-mat-mat.md), rồi dùng **lan truyền ngược** (backpropagation) tính xem mỗi trọng số nên đổi thế nào, và [gradient descent](gradient-descent.md) để đổi chúng.

Code DeepSeek-V4.1 công khai **chỉ có pha lan truyền tiến**, vì đó là code suy luận; mọi hàm đều có `@torch.inference_mode()` (tắt việc ghi lại dữ liệu cho lan truyền ngược).

## 5. nn.Module trong PyTorch

Mỗi khối mạng trong PyTorch là một lớp con của `nn.Module`:

```python
class MLP(nn.Module):
    def __init__(self, d_in, d_hid, d_out):
        super().__init__()
        self.w1 = nn.Linear(d_in, d_hid)    # tạo tham số
        self.w2 = nn.Linear(d_hid, d_out)

    def forward(self, x):                   # cách tính
        return self.w2(F.gelu(self.w1(x)))
```

Các khối lồng vào nhau: `Transformer` chứa 40 `Block`, mỗi `Block` chứa một `Attention` và một `MoE`, `MoE` chứa 384 `Expert`… (xem [Đọc code](../GIAI_THICH_DeepSeek_V4.1_Flash.md#3-các-file-code-chính)).

## 6. Định lý xấp xỉ vạn năng (ý tưởng)

Một mạng chỉ cần một lớp ẩn đủ rộng là đã xấp xỉ được bất kỳ hàm liên tục nào đến độ chính xác tuỳ ý. Đây là lý do về mặt lý thuyết mạng nơ-ron "học được mọi thứ"; thực tế thì mạng sâu học hiệu quả hơn mạng rất rộng.

## Xem thêm

- [Hàm mất mát](ham-mat-mat.md) · [Gradient descent](gradient-descent.md) · [Optimizer](optimizer.md)
- [Transformer](transformer.md): kiến trúc mạng nơ-ron dùng cho ngôn ngữ.

## Nguồn

- 3Blue1Brown, *Neural networks* (loạt video): https://www.3blue1brown.com/topics/neural-networks
- Michael Nielsen, *Neural Networks and Deep Learning* (sách miễn phí): http://neuralnetworksanddeeplearning.com/
- Goodfellow, Bengio, Courville (2016), *Deep Learning*, chương 6: https://www.deeplearningbook.org/

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (6/81): [Tham số](tham-so.md)

⬅️ Bài trước: [Hàm kích hoạt](ham-kich-hoat.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
