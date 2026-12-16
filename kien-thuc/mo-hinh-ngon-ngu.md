# Mô hình ngôn ngữ (language model)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 12/81** · Chặng 3: Mô hình ngôn ngữ · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Embedding](embedding.md) · Bài tiếp: [Lấy mẫu](lay-mau.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Mô hình ngôn ngữ là một hàm nhận một đoạn token và trả về xác suất cho token tiếp theo; lặp lại việc đoán và nối thêm từ là cách mọi chatbot sinh ra câu trả lời.

**Cần biết trước:** [Token](token.md) · [Softmax](softmax.md)
**Trang này là nền cho:** [Lấy mẫu](lay-mau.md) · [Prefill và decode](prefill-decode.md) · [Transformer](transformer.md)

---

## 1. Định nghĩa

Với chuỗi token $x_1, \dots, x_t$, mô hình ước lượng:

$$p(x_{t+1} \mid x_1, \dots, x_t)$$

tức một phân phối trên toàn bộ từ vựng (129.280 khả năng ở DeepSeek-V4.1). Theo quy tắc nhân xác suất, xác suất của cả một câu là tích các xác suất từng bước:

$$p(x_1, \dots, x_T) = \prod_{t} p(x_{t} \mid x_{<t})$$

## 2. Sinh văn bản tự hồi quy (autoregressive)

```
"Hôm nay trời"            → đoán "rất"
"Hôm nay trời rất"        → đoán "đẹp"
"Hôm nay trời rất đẹp"    → đoán "."
...
```

Mỗi bước chọn một token theo xác suất ([lấy mẫu](lay-mau.md)), nối vào, rồi đoán tiếp, tới khi gặp token kết thúc. Mỗi bước đều cần chạy mô hình một lần, đó là lý do sinh văn bản tương đối chậm và vì sao có [speculative decoding](speculative-decoding.md).

## 3. Logits

Đầu ra thô của mô hình trước softmax là một vector 129.280 số gọi là **logits**. Logit cao thì token có xác suất cao. Trong code: `logits = self.head(self.norm(h))` ([`Transformer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L1272)).

## 4. Base model và chat model

- **Base model** (mô hình gốc): chỉ qua [tiền huấn luyện](tien-huan-luyen.md). Nó viết tiếp văn bản rất giỏi nhưng không "trả lời câu hỏi" theo kiểu trợ lý. Bài báo đánh giá "DeepSeek-V4.1-Flash-Base" ở Bảng 1.
- **Chat / instruct model**: qua thêm [SFT](sft.md) và [RL](hoc-tang-cuong.md), học định dạng hội thoại, làm theo chỉ dẫn, suy luận và dùng công cụ.

## 5. "Chỉ đoán từ" thì sao lại thông minh?

Để đoán đúng token tiếp theo trong một bài toán, một đoạn code hay một cuốn tiểu thuyết, mô hình buộc phải học ngữ pháp, kiến thức, logic, cả cách người viết suy nghĩ. Mục tiêu đơn giản, nhưng muốn làm tốt thì phải "hiểu" rất nhiều. Khi mô hình đủ lớn và dữ liệu đủ nhiều, khả năng tăng đều theo quy luật gọi là **scaling laws**.

## 6. Mô hình đa phương thức (multimodal)

DeepSeek-V4.1 nhận **cả ảnh lẫn chữ** làm đầu vào nhưng chỉ sinh ra **chữ**. Ảnh được [mã hoá](vision-transformer.md) thành chuỗi vector đặt xen giữa các token chữ; phần còn lại của mô hình xử lý chúng như mọi token khác.

## Xem thêm

- [Lấy mẫu và nhiệt độ](lay-mau.md) · [Transformer](transformer.md) · [Prefill và decode](prefill-decode.md)

## Nguồn

- Radford và cộng sự (2019), *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Kaplan và cộng sự (2020), *Scaling Laws for Neural Language Models*: https://arxiv.org/abs/2001.08361
- Karpathy, video "Intro to Large Language Models": https://www.youtube.com/watch?v=zjkBMFhNj_g

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (13/81): [Lấy mẫu](lay-mau.md)

⬅️ Bài trước: [Embedding](embedding.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
