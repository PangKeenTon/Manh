# Optimizer: SGD, momentum, Adam, AdamW

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 9/81** · Chặng 2: Mạng nơ-ron và huấn luyện · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Gradient descent](gradient-descent.md) · Bài tiếp: [Token](token.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Optimizer là quy tắc quyết định mỗi bước nhích tham số bao nhiêu từ gradient; các optimizer hiện đại "nhớ" gradient cũ (momentum) và tự điều chỉnh bước cho từng tham số (Adam).

**Cần biết trước:** [Gradient descent](gradient-descent.md)
**Liên quan:** [Muon](muon.md) · [Sinkhorn](sinkhorn.md) · [Tiền huấn luyện](tien-huan-luyen.md)

---

## 1. SGD thuần

$$\theta_{t+1} = \theta_t - \eta\, g_t \qquad (g_t = \text{gradient ở bước } t)$$

Đơn giản nhưng dễ bị dao động khi gradient nhiễu.

## 2. Momentum: lăn như hòn bi

Thay vì đi theo gradient hiện tại, đi theo **trung bình trượt** của các gradient gần đây:

$$M_t = \beta M_{t-1} + (1-\beta)\, g_t, \qquad \theta_{t+1} = \theta_t - \eta\, M_t$$

β (thường 0,9 đến 0,95) là "quán tính". Các thành phần ngẫu nhiên triệt tiêu nhau, thành phần ổn định cộng dồn lại, nên giống hòn bi lăn xuống dốc: ít bị lắc theo từng gợn nhỏ.

### Nesterov momentum

Biến thể "nhìn trước một bước": dùng $\hat G_t = \beta M_t + (1-\beta) g_t$ thay cho $M_t$ khi cập nhật. Thuật toán 1 trong bài V4.1 dùng đúng dạng này (dòng 2: "Nesterov momentum").

## 3. Adam: bước riêng cho từng tham số

Adam giữ **hai** trung bình trượt cho mỗi tham số: của gradient (m) và của bình phương gradient (v):

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$\theta_{t+1} = \theta_t - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon}$$

($\hat m, \hat v$ là bản đã hiệu chỉnh độ lệch lúc đầu.) Tham số nào có gradient luôn lớn thì bị chia cho số lớn, tức bước nhỏ lại; tham số gradient nhỏ thì được bước tương đối dài hơn.

**Chi phí bộ nhớ:** Adam lưu 2 số (m, v) cho **mỗi** tham số. Với hàng trăm tỷ tham số, phần này rất lớn. Đây là lý do V4.1 **không** dùng Adam cho bảng Engram 196 tỷ tham số (xem [Sinkhorn](sinkhorn.md)).

## 4. AdamW và weight decay

**Weight decay** (suy giảm trọng số): mỗi bước kéo nhẹ tham số về 0, $\theta \leftarrow \theta - \eta\lambda\theta$, để tham số không phình to và mô hình bớt học thuộc lòng. **AdamW** tách bước này ra khỏi phép chia của Adam ("decoupled"), cho kết quả tốt hơn.

## 5. DeepSeek-V4.1 dùng optimizer nào cho phần nào

| Loại tham số | Optimizer | Siêu tham số (mục 4.2.2) |
|---|---|---|
| Ma trận của các lớp tuyến tính (backbone, chiếu Engram, chiếu ảnh) | [Muon](muon.md) | momentum 0,95; weight decay 0,1; RMS cập nhật 0,18 |
| Ma trận Query và Key | **Muon theo từng head** | như trên |
| Bảng Engram, embedding token, đầu ra (prediction head) | **Momentum + [Sinkhorn](sinkhorn.md)** | K = 11 vòng, τ = 10⁻³, ε = 10⁻²⁰; không weight decay; Engram có tốc độ học ×5 |
| Trọng số RMSNorm, bias, hệ số tỉ lệ | AdamW | β₁ = 0,9; β₂ = 0,95; ε = 10⁻²⁰; weight decay 0,1 (bias và hệ số tỉ lệ thì không) |

Bộ mã hoá ảnh bị **đóng băng** (không cập nhật) cho tới giai đoạn giảm tốc độ học, rồi mới được mở ra huấn luyện cùng với tốc độ học nhỏ hơn.

## Xem thêm

- [Muon](muon.md) · [Sinkhorn](sinkhorn.md) · [Gradient descent](gradient-descent.md)

## Nguồn

- Kingma & Ba (2014), *Adam: A Method for Stochastic Optimization*: https://arxiv.org/abs/1412.6980
- Loshchilov & Hutter (2019), *Decoupled Weight Decay Regularization* (AdamW): https://arxiv.org/abs/1711.05101
- Sebastian Ruder (2016), *An overview of gradient descent optimization algorithms*: https://arxiv.org/abs/1609.04747
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.5 và 4.2.2.

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 2: Mạng nơ-ron và huấn luyện**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-2--mạng-nơ-ron-và-huấn-luyện).

### ➡️ Bài tiếp theo (10/81): [Token](token.md)

⬅️ Bài trước: [Gradient descent](gradient-descent.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
