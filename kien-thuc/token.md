# Token và tokenizer

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 10/81** · Chặng 3: Mô hình ngôn ngữ · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Optimizer](optimizer.md) · Bài tiếp: [Embedding](embedding.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Mô hình không đọc chữ cái hay từ mà đọc các mảnh gọi là token, mỗi token có một số hiệu (id); bộ cắt văn bản thành token gọi là tokenizer.

**Cần biết trước:** không.
**Trang này là nền cho:** [Embedding](embedding.md) · [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md) · [Engram](engram.md)

---

## 1. Vì sao không dùng chữ cái hay từ nguyên

| Cách cắt | Ưu | Nhược |
|---|---|---|
| Từng chữ cái | Từ vựng nhỏ (~vài trăm) | Chuỗi rất dài, mô hình phải tự học ghép chữ thành từ |
| Từng từ | Chuỗi ngắn | Từ vựng khổng lồ; gặp từ mới thì chịu |
| **Mảnh con của từ (subword)** | Cân bằng: từ phổ biến là 1 token, từ hiếm ghép từ vài mảnh | Cách cắt đôi khi khó đoán |

Mọi mô hình ngôn ngữ lớn hiện nay đều dùng subword.

## 2. BPE: cách học bảng token

**Byte Pair Encoding** (BPE), cách làm phổ biến nhất:

1. Bắt đầu với các ký tự (hoặc byte) đơn lẻ.
2. Đếm trong kho văn bản xem cặp liền nhau nào xuất hiện nhiều nhất, ví dụ "n" + "g".
3. Gộp cặp đó thành một token mới "ng".
4. Lặp lại tới khi đủ số token mong muốn.

Kết quả: "nguyễn" có thể thành `ng` + `uy` + `ễn` hoặc một token nguyên, tuỳ độ phổ biến trong dữ liệu.

## 3. Con số trong DeepSeek-V4.1

- Từ vựng: **129.280** token (`vocab_size`).
- Có các **token đặc biệt** để đánh dấu cấu trúc hội thoại (bắt đầu lượt người dùng, trợ lý, suy nghĩ…), ảnh (`<｜deepseek_image｜>`, id 129264) và token "nhiễu" cho [DSpark](dspark.md) (id 128799).
- Cách định dạng hội thoại thành chuỗi token nằm trong [`encoding/encoding.py`](../DeepSeek-V4.1-Flash/encoding/encoding.py).

## 4. Token ảnh

Ảnh không có chữ, nhưng vẫn được biến thành chuỗi "token": [bộ mã hoá ảnh](vision-transformer.md) cắt ảnh thành ô 14×14 điểm ảnh, xử lý, rồi gộp mỗi 3×3 ô thành một vector. Mỗi vector đó chiếm một vị trí token trong chuỗi, xen với token chữ. Có thêm token đánh dấu bắt đầu ảnh, kết thúc ảnh và xuống dòng giữa các hàng ô.

## 5. Tokenizer nén của Engram

[Engram](engram.md) dùng một bảng token **nén**: chuẩn hoá Unicode (NFKC, NFD), bỏ dấu, viết thường, gộp khoảng trắng. Nhờ vậy "The", " the", "THE" thành cùng một id. 129.280 token nén còn **99.092** id. Code: [`build_compressed_token_map`](../DeepSeek-V4.1-Flash/inference/engram.py#L17).

Lưu ý: vì bỏ dấu nên với tiếng Việt, "mà", "má", "mả" có thể bị gộp làm một trong bảng nén này; nhưng chỉ Engram dùng bảng nén, mô hình chính vẫn thấy token gốc.

## 6. Token và chi phí

- Độ dài ngữ cảnh, giá API, tốc độ đều đo bằng token.
- Tiếng Anh: trung bình khoảng 0,75 từ/token. Tiếng Việt thường tốn nhiều token hơn cho cùng nội dung, tuỳ tokenizer.
- 1 triệu token ≈ vài cuốn tiểu thuyết, hoặc một kho mã nguồn cỡ vừa.

## Xem thêm

- [Embedding](embedding.md): bước tiếp theo, đổi id token thành vector.
- [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md)

## Nguồn

- Sennrich, Haddow, Birch (2016), *Neural Machine Translation of Rare Words with Subword Units* (BPE): https://arxiv.org/abs/1508.07909
- Karpathy, video "Let's build the GPT Tokenizer": https://www.youtube.com/watch?v=zduSFxRajkE
- File [`tokenizer_config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) của DeepSeek-V4.1-Flash.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (11/81): [Embedding](embedding.md)

⬅️ Bài trước: [Optimizer](optimizer.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
