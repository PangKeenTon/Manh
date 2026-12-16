# Attention sink ("chỗ trống" để không chú ý)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 21/81** · Chặng 4: Transformer · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [MHA, GQA, MLA](mha-gqa-mla.md) · Bài tiếp: [KV cache](kv-cache.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Softmax buộc các trọng số attention cộng lại bằng 1, nên head nào cũng phải chú ý vào đâu đó; attention sink thêm một "chỗ trống" học được ở mẫu số để head có thể chú ý ít đi hoặc không chú ý gì.

**Cần biết trước:** [Attention](attention.md) · [Softmax](softmax.md)

---

## 1. Vấn đề

Có lúc một head không tìm thấy gì liên quan trong ngữ cảnh. Với softmax thường, nó vẫn phải phân phối 100% trọng số. Thực tế người ta quan sát thấy các mô hình tự "chế" ra chỗ đổ: dồn trọng số vào token đầu tiên (thường là token bắt đầu văn bản). Hiện tượng này được gọi là **attention sink**.

## 2. Sink tường minh

Thay vì để mô hình tự chế, ta thêm một số $s_h$ học được cho mỗi head:

$$o = \frac{\sum_j e^{q\cdot k_j}\, v_j}{\sum_j e^{q\cdot k_j} + e^{s_h}}$$

- $s_h$ lớn thì mẫu số lớn, nên đầu ra nhỏ: head "im lặng".
- $s_h$ rất âm thì quay về softmax thường.

## 3. Trong DeepSeek-V4.1

Mỗi lớp có `attn_sink`, một vector 64 số (một số cho mỗi head). Trong kernel [`sparse_attn_kernel`](../DeepSeek-V4.1-Flash/inference/kernel.py#L311):

```
sum_exp[i] += exp(attn_sink[i] - scores_max[i])   # cộng sink vào mẫu số
acc_o[i, j] /= sum_exp[i]
```

Sink đặc biệt hữu ích ở V4.1, vì mỗi query chỉ nhìn **128 token gần + 512 mục được chọn**: nếu không có mục nào hợp, head có thể "bỏ phiếu trắng" thay vì buộc phải trộn thông tin không liên quan.

## Xem thêm

- [Attention](attention.md) · [FlashAttention](flash-attention.md) · [Sparse attention](sparse-attention.md)

## Nguồn

- Xiao và cộng sự (2023), *Efficient Streaming Language Models with Attention Sinks*: https://arxiv.org/abs/2309.17453
- Miller (2023), *Attention Is Off By One* (ý tưởng "softmax + 1"): https://www.evanmiller.org/attention-is-off-by-one.html

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 4: Transformer**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-4--transformer).

### ➡️ Bài tiếp theo (22/81): [KV cache](kv-cache.md)

⬅️ Bài trước: [MHA, GQA, MLA](mha-gqa-mla.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
