# Reasoning effort (mức nỗ lực suy luận)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 76/81** · Chặng 12: Huấn luyện mô hình lớn · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Chưng cất](chung-cat.md) · Bài tiếp: [Agent](agent.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Một con số $b$ từ 1 đến 100 đặt ở đầu prompt cho mô hình biết nên suy nghĩ kỹ đến đâu. Khi RL, câu trả lời dài bị **phạt nặng ở $b$ thấp** và **phạt nhẹ ở $b$ cao**, nên mô hình học cách điều chỉnh độ dài suy nghĩ theo $b$.

**Cần biết trước:** [Học tăng cường](hoc-tang-cuong.md) · [SFT](sft.md)

---

## 1. Vì sao cần

Chi phí phục vụ tỉ lệ với **số token đầu ra**. Câu hỏi dễ không cần suy nghĩ 20.000 token; bài khó thì cần. Một mô hình duy nhất nên cho phép người dùng chọn điểm cân bằng giữa chi phí và chất lượng.

## 2. Cách huấn luyện (công thức 8–10)

Thêm vào system prompt:

```
Reasoning Effort: {b} (range 1-100, the higher the value, the more thorough the reasoning)
```

**(8)** Với mỗi đề $x$, lấy mẫu $M_b$ câu trả lời ở **mỗi** mức $b$ trong tập huấn luyện $\mathcal{B}$:

$$z_{b,j} \sim \pi_\theta(\cdot \mid x, b)$$

Câu trả lời cùng $(x, b)$ tạo một **nhóm con**; lợi thế GRPO tính **trong nhóm con**, nên mức $b$ khác nhau không bị so trực tiếp với nhau.

**(9)** Phạt độ dài:

$$r^{\text{len}}_{b,j} = -\min\!\Big(C_{\max},\ k(b) \cdot \frac{\ell_{b,j}}{L_{\text{norm}}}\Big)$$

($\ell$: số token suy luận; $L_{\text{norm}}$: độ dài tham chiếu; $C_{\max}$: mức phạt tối đa.)

**(10)** Hệ số phạt **giảm theo hàm mũ** khi $b$ tăng:

$$k(b) = k_0 \exp\!\Big(-\frac{b - b_{\min}}{\tau}\Big), \qquad \tau = \lambda \Delta b$$

Mỗi khi $b$ tăng thêm $\tau$, mức phạt nhân với $e^{-1} \approx 0{,}37$.

### Ví dụ số (giả định $k_0 = 1$, $b_{\min} = 25$, $\tau = 25$, $L_{\text{norm}} = 10.000$)

| $b$ | $k(b)$ | Phạt cho 20.000 token |
|---|---|---|
| 25 | 1,00 | −2,00 (hoặc $C_{\max}$ nếu nhỏ hơn) |
| 50 | 0,37 | −0,74 |
| 75 | 0,14 | −0,27 |
| 100 | 0,05 | −0,10 |

Ở $b = 25$, viết dài gần như luôn lỗ; ở $b = 100$, viết dài thoải mái nếu giúp làm đúng.

## 3. Khi dùng

| Mức API | $b$ |
|---|---|
| `low` | 50 |
| `high` (mặc định) | 75 |
| `max` | 100 |

Giá trị trung gian (ví dụ 60) vẫn dùng được: mô hình **nội suy** hành vi dù chỉ huấn luyện trên vài mức.

## 4. Kết quả (Hình 9)

- Tăng $b$ từ 25 lên 100: trung bình 8 bài suy luận 67,1% → 76,3%; DeepSWE 66,0% → 74,2%; Terminal-Bench 2.1 82,4% → 90,6%; tổng token tăng khoảng **2,5 lần**.
- **Lợi ích dồn ở đầu:** mức 60–80 đã đạt phần lớn độ chính xác của mức tối đa với chưa đến nửa số token.
- Điều khiển học trên câu trả lời đơn **chuyển giao** sang agent nhiều lượt.

## 5. Trong code

[`encoding.py`](../DeepSeek-V4.1-Flash/encoding/encoding.py#L456) có `render_reasoning_effort`, ánh xạ `"low"/"high"/"max"` thành 50/75/100; chỉ hiển thị ở chế độ `thinking` và chỉ ở đầu hội thoại.

## Xem thêm

- [Học tăng cường](hoc-tang-cuong.md) · [Agent](agent.md) · [Đánh giá](danh-gia.md)

## Nguồn

- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 5.1.4, 5.3.3 và Phụ lục C.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (77/81): [Agent](agent.md)

⬅️ Bài trước: [Chưng cất](chung-cat.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
