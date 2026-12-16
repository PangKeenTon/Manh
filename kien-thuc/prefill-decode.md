# Prefill và decode

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 23/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [KV cache](kv-cache.md) · Bài tiếp: [Prefix caching](prefix-caching.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Chạy một mô hình ngôn ngữ gồm hai giai đoạn: prefill đọc toàn bộ đầu vào một lượt (nặng về tính toán), và decode sinh từng token đầu ra (nặng về đọc bộ nhớ). Hai giai đoạn có điểm nghẽn khác nhau nên được tối ưu khác nhau.

**Cần biết trước:** [KV cache](kv-cache.md) · [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md)
**Liên quan:** [CED](ced.md) · [Phần cứng GPU](phan-cung-gpu.md) · [Speculative decoding](speculative-decoding.md)

---

## 1. Prefill

- Đầu vào: cả prompt, có thể hàng trăm nghìn token.
- Mọi token được xử lý **song song** trong một lần chạy, rồi ghi vào KV cache.
- Điểm nghẽn: **tính toán** (FLOPs). GPU chạy gần hết công suất.
- Thời gian người dùng cảm nhận: **thời gian tới token đầu tiên** (TTFT).

## 2. Decode

- Mỗi bước chỉ xử lý **1 token mới** (hoặc vài token nếu dùng [speculative decoding](speculative-decoding.md)).
- Phải **đọc lại** toàn bộ trọng số đang dùng và KV cache liên quan.
- Điểm nghẽn: **băng thông bộ nhớ**. GPU tính rất nhanh nhưng phải chờ dữ liệu.
- Thời gian người dùng cảm nhận: **tốc độ sinh** (token/giây).

## 3. Vì sao agent làm prefill trở nên đắt

Agent gọi công cụ liên tục. Mỗi lần công cụ trả kết quả, một đoạn input mới được nối vào và phải prefill. Kể cả khi phần đầu đã có sẵn trong [prefix cache](prefix-caching.md), phần mới vẫn phải đi qua mô hình. Bài báo gọi các tải công việc này là **input-heavy**: số token đọc vào nhiều hơn rất nhiều so với số token sinh ra.

## 4. DeepSeek-V4.1 tối ưu từng giai đoạn thế nào

| | Prefill | Decode |
|---|---|---|
| Tham số kích hoạt | **8B** | **16B** |
| Vì sao | [CED](ced.md): phần lớn prompt chỉ đi qua 20 lớp encoder | Token mới đi qua đủ 40 lớp |
| Mẹo bổ sung | [Decoder SWA Bounded Replay](swa-bounded-replay.md): decoder chỉ chạy trên 128 token cuối | [Indexer phân cấp](hierarchical-sparse-indexer.md), [DSpark](dspark.md), KV nhỏ (890 byte/token) |
| Số kernel mỗi lớp (lớp Reuse) | 15 | 11 |

Hình 2 của bài: kéo ngữ cảnh từ 4K lên 1M (gấp 256 lần) thì FLOPs cho mỗi token decode của V4.1 chỉ tăng khoảng 1/4.

## 5. Tách rời các giai đoạn khi triển khai

DeepSeek dùng mô hình **EPD** (Encoder–Prefill–Decode disaggregation): mã hoá ảnh, prefill và decode chạy trên các nhóm máy riêng, mở rộng độc lập và chạy chồng lên nhau (mục 3.2).

## 6. Trong code mẫu

[`generate.py`](../DeepSeek-V4.1-Flash/inference/generate.py#L29): lần gọi đầu `model.forward(tokens[:, 0:min_prompt_len], 0)` là prefill (`start_pos == 0`); sau đó mỗi vòng lặp gọi với 1 token là decode. Trong `model.py`, nhiều hàm có hai nhánh `if start_pos == 0:` (prefill) và `else:` (decode).

## Xem thêm

- [KV cache](kv-cache.md) · [CED](ced.md) · [Phần cứng GPU](phan-cung-gpu.md)

## Nguồn

- Patel và cộng sự (2023), *Splitwise: Efficient generative LLM inference using phase splitting*: https://arxiv.org/abs/2311.18677
- Zhong và cộng sự (2024), *DistServe: Disaggregating Prefill and Decoding*: https://arxiv.org/abs/2401.09670
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 1, 2.2, 3.2 và Hình 2.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (24/81): [Prefix caching](prefix-caching.md)

⬅️ Bài trước: [KV cache](kv-cache.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
