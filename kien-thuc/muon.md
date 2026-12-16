# Muon và Muon theo từng head

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 56/81** · Chặng 9: mHC: nhiều luồng residual · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [mHC](mhc.md) · Bài tiếp: [Hàm băm](ham-bam.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Muon là optimizer cho các tham số dạng ma trận: nó lấy hướng momentum rồi "trực giao hoá" thành một ma trận mà mọi hướng đều có độ lớn bằng nhau, để bước cập nhật không bị một vài hướng lấn át.

**Cần biết trước:** [Optimizer](optimizer.md) · [Ma trận](ma-tran.md)
**Liên quan:** [Sinkhorn](sinkhorn.md) · [Attention](attention.md)

---

## 1. Vấn đề Muon giải quyết

Với một ma trận trọng số $W$, ma trận cập nhật (momentum của gradient) thường có vài "hướng" rất mạnh và nhiều hướng rất yếu. Đi theo nó thì mô hình chủ yếu học theo vài hướng mạnh. Muon ép mọi hướng có cùng độ lớn, nên các hướng yếu nhưng hữu ích cũng được học.

## 2. Thuật toán (bản đơn giản)

1. Momentum: $M_t = \beta M_{t-1} + G_t$ (có thể dùng Nesterov).
2. **Trực giao hoá:** thay $M_t$ bằng ma trận trực giao "gần nó nhất". Nếu phân rã $M = U\Sigma V^\top$ (SVD) thì kết quả là $UV^\top$, tức mọi giá trị kỳ dị (singular value) trong Σ được đặt bằng 1.
3. Cập nhật: $W \leftarrow W - \eta \cdot \text{hệ số} \cdot UV^\top$.

Tính SVD rất đắt, nên Muon dùng **lặp Newton–Schulz**: vài bước nhân ma trận (khoảng 5) cho ra kết quả xấp xỉ, chạy rất nhanh trên GPU.

### Điều chỉnh độ lớn bước

Kimi/Moonlight (Liu và cộng sự, 2025) đề xuất nhân bước cập nhật để RMS của nó bằng khoảng 0,2, ngang với độ lớn bước của AdamW; nhờ đó dùng lại được tốc độ học quen thuộc của AdamW. DeepSeek-V4.1 dùng **0,18** (mục 4.2.2).

## 3. Muon theo từng head (head-wise Muon)

Ma trận Query $W_Q$ thực chất là nhiều ma trận nhỏ ghép lại, mỗi [head attention](attention.md) một phần. Muon thường trực giao hoá cả ma trận lớn một lúc, tức là dùng **một bộ tiền điều kiện chung** cho mọi head. **Muon theo từng head** tách $W_Q$ (và $W_K$) theo head rồi trực giao hoá **riêng từng phần**.

Lý do: các head rất khác nhau, có head nhìn gần, head nhìn xa, head để ý cú pháp… Bài báo dẫn Zhang và cộng sự (2024) về tính "không đồng nhất" giữa các head. Theo bài, cách này tốt hơn Muon thường, và GLM-5, Kimi-K3 cũng thấy điều tương tự.

## 4. Muon dùng cho cái gì, không dùng cho cái gì

- **Dùng cho:** ma trận của các lớp tuyến tính hai chiều (attention, expert, chiếu Engram, chiếu ảnh).
- **Không dùng cho:** vector (bias, trọng số norm), dùng AdamW thay; và các bảng tra khổng lồ (embedding, Engram, đầu ra), vì chúng có cấu trúc "hàng = token" đặc biệt nên V4.1 dùng [Sinkhorn](sinkhorn.md).

## 5. Liên hệ với Sinkhorn

Bài báo mô tả bộ tối ưu Sinkhorn của V4.1 là "cùng quy trình như Muon, chỉ thay trực giao hoá Newton–Schulz bằng cân bằng Sinkhorn". Cả hai đều biến bước cập nhật thành một ma trận "đều đặn": Muon làm đều theo **giá trị kỳ dị**, Sinkhorn làm đều theo **hàng và cột**.

## Xem thêm

- [Optimizer](optimizer.md) · [Sinkhorn](sinkhorn.md)

## Nguồn

- Keller Jordan và cộng sự (2024), *Muon: An optimizer for hidden layers in neural networks*: https://kellerjordan.github.io/posts/muon/
- Liu và cộng sự (2025), *Muon is Scalable for LLM Training* (Moonlight): https://arxiv.org/abs/2502.16982
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.5.

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 9: mHC: nhiều luồng residual**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-9--mhc-nhiều-luồng-residual).

### ➡️ Bài tiếp theo (57/81): [Hàm băm](ham-bam.md)

⬅️ Bài trước: [mHC](mhc.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
