# Embedding

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 11/81** · Chặng 3: Mô hình ngôn ngữ · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Token](token.md) · Bài tiếp: [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Embedding là một bảng tra khổng lồ, mỗi token ứng với một hàng là một vector; đó là bước đầu tiên đổi chữ thành số trước khi vào mô hình.

**Cần biết trước:** [Token](token.md) · [Vector](vector.md)
**Liên quan:** [Engram](engram.md) · [Transformer](transformer.md)

---

## 1. Bảng tra

Một ma trận kích thước (số token trong từ vựng) × (chiều ẩn). Với DeepSeek-V4.1: **129.280 × 5120 ≈ 662 triệu tham số**. Token có id 42 thì lấy hàng thứ 42. Trong PyTorch là `F.embedding(ids, weight)`, hay `ParallelEmbedding` trong [`model.py`](../DeepSeek-V4.1-Flash/inference/model.py#L152).

Về toán, tra hàng thứ i tương đương nhân ma trận với một vector "one-hot" (toàn 0, riêng vị trí i bằng 1), nhưng tra trực tiếp thì nhanh hơn rất nhiều.

## 2. Embedding được học

Lúc đầu các hàng là số ngẫu nhiên. Trong huấn luyện, gradient đẩy các token dùng trong ngữ cảnh giống nhau ("mèo", "chó") lại gần nhau. Kết quả nổi tiếng từ word2vec: vector("vua") − vector("đàn ông") + vector("phụ nữ") ≈ vector("nữ hoàng").

## 3. Embedding đầu vào và "đầu ra" (prediction head)

Ở cuối mô hình có một ma trận tương tự (gọi là **head** hay **unembedding**) đổi vector 5120 chiều thành 129.280 điểm số, mỗi token một điểm, rồi [softmax](softmax.md) thành xác suất. Một số mô hình dùng chung một ma trận cho cả hai đầu (weight tying); trong code V4.1 thì là hai ma trận riêng (`self.embed` và `self.head`).

## 4. Cập nhật embedding khi huấn luyện

Mỗi lô dữ liệu chỉ chứa một phần nhỏ từ vựng, nên phần lớn các hàng có gradient bằng 0 ở mỗi bước. V4.1 cập nhật bảng embedding, đầu ra và bảng Engram bằng **momentum + [Sinkhorn](sinkhorn.md)**, có cơ chế bỏ qua các hàng gần như bằng 0.

## 5. Các "embedding" khác trong V4.1

| Embedding | Kích thước | Trang |
|---|---|---|
| Token | 129.280 × 5120 | trang này |
| Engram (2 bảng) | ~384 triệu hàng × 256 mỗi bảng, lưu FP8 | [Engram](engram.md) |
| Vị trí | không có bảng; dùng [RoPE](rope.md) xoay vector | [RoPE](rope.md) |
| Ảnh | vector từ [ViT](vision-transformer.md) đặt vào vị trí token ảnh | [Vision Transformer](vision-transformer.md) |
| Bắt đầu/kết thúc ảnh, xuống dòng | 3 vector học được | `image_start`, `image_end`, `image_newline` |

## Xem thêm

- [Token](token.md) · [Engram](engram.md) · [Transformer](transformer.md)

## Nguồn

- Mikolov và cộng sự (2013), *word2vec*: https://arxiv.org/abs/1301.3781
- Jay Alammar, *The Illustrated Word2vec*: https://jalammar.github.io/illustrated-word2vec/

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (12/81): [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md)

⬅️ Bài trước: [Token](token.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
