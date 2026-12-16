# Gradient descent và lan truyền ngược

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 8/81** · Chặng 2: Mạng nơ-ron và huấn luyện · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Hàm mất mát](ham-mat-mat.md) · Bài tiếp: [Optimizer](optimizer.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Gradient cho biết nếu nhích mỗi tham số lên một chút thì loss tăng hay giảm bao nhiêu; gradient descent nhích mọi tham số ngược chiều gradient để loss giảm, và lặp lại hàng triệu lần.

**Cần biết trước:** [Hàm mất mát](ham-mat-mat.md) · [Tham số](tham-so.md)
**Trang này là nền cho:** [Optimizer](optimizer.md) · [Muon](muon.md) · [Tiền huấn luyện](tien-huan-luyen.md)

---

## 1. Hình ảnh: xuống núi trong sương mù

Bạn đứng trên sườn núi, sương mù dày, muốn xuống thung lũng (loss thấp nhất). Bạn không thấy đường, nhưng cảm nhận được **độ dốc** dưới chân. Chiến lược: bước một bước nhỏ về phía dốc xuống, rồi lặp lại.

- Vị trí của bạn = giá trị của mọi tham số (hàng tỷ chiều).
- Độ cao = loss.
- Độ dốc = **gradient**.
- Độ dài bước = **tốc độ học** (learning rate, η).

## 2. Công thức

$$\theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}$$

$\nabla_\theta \mathcal{L}$ (đọc là "nabla") là vector các đạo hàm riêng $\partial \mathcal{L}/\partial \theta_i$: với mỗi tham số, loss thay đổi bao nhiêu khi tham số đó tăng một chút.

### Ví dụ một tham số

Loss $\mathcal{L}(w) = (w-3)^2$, bắt đầu $w=0$, η = 0,1.

```
đạo hàm L'(w) = 2(w − 3)
bước 1: L'(0)   = −6     → w = 0   − 0.1×(−6)   = 0.6
bước 2: L'(0.6) = −4.8   → w = 0.6 − 0.1×(−4.8) = 1.08
bước 3: L'(1.08)= −3.84  → w = 1.464
...  w tiến dần về 3, là điểm loss = 0
```

- η quá lớn: nhảy qua lại quanh đáy, thậm chí văng ra xa.
- η quá nhỏ: đi rất chậm.

## 3. Lan truyền ngược (backpropagation)

Mạng nơ-ron là hàm lồng nhau: $\mathcal{L}(f_3(f_2(f_1(x))))$. **Quy tắc chuỗi** của đạo hàm cho phép tính gradient từ cuối mạng ngược về đầu, mỗi lớp chỉ cần biết gradient của lớp phía sau nó. Thư viện như PyTorch làm việc này tự động (autograd): bạn chỉ viết `forward`, còn `loss.backward()` tự tính mọi gradient.

## 4. Mini-batch và SGD

Tính loss trên toàn bộ dữ liệu cho mỗi bước thì quá đắt. Thay vào đó mỗi bước chỉ dùng một **lô** (batch) nhỏ dữ liệu ngẫu nhiên; gradient khi đó là ước lượng có nhiễu. Cách này gọi là **SGD** (stochastic gradient descent).

DeepSeek-V4.1 dùng lô **100,6 triệu token** mỗi bước; 45 nghìn tỷ token chia cho kích thước lô cho ra khoảng 450 nghìn bước cập nhật.

## 5. Lịch tốc độ học (learning rate schedule)

Tốc độ học thường thay đổi theo thời gian. Lịch của DeepSeek-V4.1 (mục 4.2.2 của bài):

1. **Khởi động** (warmup): tăng tuyến tính trong 2000 bước đầu, để tránh "sốc" khi tham số còn ngẫu nhiên.
2. **Giữ** ở 2,6 × 10⁻⁴ đến 28 nghìn tỷ token.
3. **Giảm** theo đường cosine xuống 2,6 × 10⁻⁵ trong khoảng 28T → 40T token.
4. **Giữ** ở mức thấp từ 40T đến 45T token.

## 6. Vấn đề và cách khắc phục

| Vấn đề | Cách xử lý thường gặp |
|---|---|
| Gradient nhiễu, đổi hướng liên tục | Momentum (xem [Optimizer](optimizer.md)) |
| Mỗi tham số cần bước dài ngắn khác nhau | Adam (thích nghi theo từng tham số) |
| Ma trận cập nhật "lệch" về vài hướng | [Muon](muon.md) (trực giao hoá) |
| Bảng embedding quá lớn để giữ trạng thái Adam | Momentum + [Sinkhorn](sinkhorn.md) (V4.1) |
| Giá trị phình to và huấn luyện mất ổn định | Chuẩn hoá ([RMSNorm](rmsnorm.md)), kẹp giá trị, [mHC](mhc.md) |

## Xem thêm

- [Optimizer: SGD, momentum, Adam, AdamW](optimizer.md)
- [Muon](muon.md) · [Sinkhorn](sinkhorn.md)

## Nguồn

- 3Blue1Brown, *Neural networks*, tập 2 "Gradient descent" và tập 4 "Backpropagation calculus": https://www.3blue1brown.com/topics/neural-networks
- Karpathy, *micrograd* (tự viết autograd trong ~100 dòng): https://github.com/karpathy/micrograd
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 4.2.2.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (9/81): [Optimizer](optimizer.md)

⬅️ Bài trước: [Hàm mất mát](ham-mat-mat.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
