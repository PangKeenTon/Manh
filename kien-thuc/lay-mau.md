# Lấy mẫu (sampling) và nhiệt độ

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 13/81** · Chặng 3: Mô hình ngôn ngữ · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md) · Bài tiếp: [Transformer](transformer.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Sau khi có xác suất cho mọi token, mô hình phải chọn một token; "lấy mẫu" là bốc thăm theo xác suất, còn "nhiệt độ" điều chỉnh mức liều lĩnh của việc bốc thăm.

**Cần biết trước:** [Softmax](softmax.md) · [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md)
**Liên quan:** [Speculative decoding](speculative-decoding.md) · [DSpark](dspark.md)

---

## 1. Các cách chọn

| Cách | Làm gì | Hệ quả |
|---|---|---|
| **Greedy** (tham lam) | Luôn lấy token xác suất cao nhất | Ổn định nhưng dễ lặp lại, nhàm chán |
| **Lấy mẫu** | Bốc thăm theo đúng xác suất | Đa dạng, tự nhiên hơn |
| **Top-k / top-p** | Chỉ bốc trong k token đầu, hoặc trong nhóm có tổng xác suất p | Tránh các token rất hiếm và vô lý |

## 2. Nhiệt độ (temperature)

Chia logits cho T trước softmax:

$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

### Ví dụ: logits `[2.2, 1.7, 1.2]` cho "đẹp", "nóng", "lạnh"

| T | đẹp | nóng | lạnh |
|---|---|---|---|
| 0,5 | 0,67 | 0,24 | 0,09 |
| 1,0 | 0,51 | 0,31 | 0,19 |
| 2,0 | 0,42 | 0,33 | 0,25 |

T → 0 thì giống greedy; T lớn thì gần như bốc ngẫu nhiên đều. DeepSeek khuyến nghị T = 0,6 cho chế độ chat tương tác (lệnh mẫu trong [`inference/README.md`](../DeepSeek-V4.1-Flash/inference/README.md)).

## 3. Mẹo Gumbel-max trong code DeepSeek

```python
def sample(logits, temperature):
    if temperature == 0:
        return logits.argmax(dim=-1)            # greedy
    probs = torch.softmax(logits / temperature, dim=-1)
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)
```

([`model.py:1288`](../DeepSeek-V4.1-Flash/inference/model.py#L1288)) Chia mỗi xác suất cho một số ngẫu nhiên theo phân phối mũ rồi lấy lớn nhất. Về mặt toán học, kết quả có đúng phân phối như bốc thăm thông thường, nhưng chạy hoàn toàn trên GPU, không phải chờ CPU, nên nhanh hơn `torch.multinomial`.

## 4. Lấy mẫu và RL

Trong [học tăng cường](hoc-tang-cuong.md), mô hình sinh nhiều câu trả lời khác nhau cho cùng một câu hỏi bằng cách lấy mẫu (nhiệt độ > 0), rồi so sánh chúng với nhau. Không có sự đa dạng này thì không có gì để học.

## Xem thêm

- [Speculative decoding](speculative-decoding.md): kiểm tra nhiều token nháp vẫn giữ đúng phân phối lấy mẫu.

## Nguồn

- Holtzman và cộng sự (2019), *The Curious Case of Neural Text Degeneration* (top-p): https://arxiv.org/abs/1904.09751
- Gumbel-max trick: Maddison và cộng sự (2014), *A* Sampling*: https://arxiv.org/abs/1411.0030

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 3: Mô hình ngôn ngữ**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-3--mô-hình-ngôn-ngữ).

### ➡️ Bài tiếp theo (14/81): [Transformer](transformer.md)

⬅️ Bài trước: [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
