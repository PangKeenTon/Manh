# KV cache

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 22/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Attention sink](attention-sink.md) · Bài tiếp: [Prefill và decode](prefill-decode.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Khi sinh văn bản từng token một, mô hình lưu lại Key và Value của mọi token đã thấy để khỏi tính lại; kho lưu đó là KV cache. Nó lớn dần theo độ dài ngữ cảnh và là điểm nghẽn chính khi phục vụ ngữ cảnh dài. **Đây là thứ cả bài báo DeepSeek-V4.1 muốn thu nhỏ.**

**Cần biết trước:** [Attention](attention.md) · [Prefill và decode](prefill-decode.md)
**Các cách thu nhỏ:** [MHA/GQA/MLA](mha-gqa-mla.md) · [Nén KV](nen-kv.md) · [Chia sẻ KV giữa các lớp](chia-se-kv-giua-lop.md) · [CSA2](csa2.md) · [Lượng tử hoá](luong-tu-hoa.md) · [Sliding window](sliding-window-attention.md)

---

## 1. Vì sao cần cache

Sinh token thứ 1001 cần Query của nó so với Key, Value của 1000 token trước, **ở mọi lớp**. K, V của 1000 token đó không đổi (vì attention là nhân quả, token cũ không bị ảnh hưởng bởi token mới). Tính lại thì lãng phí, nên ta lưu lại.

- Không có cache: sinh N token tốn khoảng $N^2$ lần chạy mô hình trên một token.
- Có cache: mỗi bước chỉ chạy 1 token mới, rồi **đọc** cache.

## 2. Kích thước KV cache

$$\text{byte/token} = \sum_{\text{lớp có lưu}} (\text{số vector lưu} \times \text{số chiều} \times \text{byte mỗi số}) \;/\; \text{tỉ lệ nén}$$

Tổng = byte/token × số token × số yêu cầu đang phục vụ.

### Ví dụ: Transformer "cổ điển"

Mô hình 40 lớp, 64 head × 128 chiều, lưu cả K lẫn V bằng BF16 (2 byte):

```
40 lớp × 2 (K,V) × 64 × 128 × 2 byte = 1.310.720 byte ≈ 1,3 MB mỗi token
1 triệu token ≈ 1,3 TB
```

Không GPU nào chứa nổi. Một GPU H100 có 80 GB.

### DeepSeek-V4.1-Flash: 890 byte/token

| Thành phần | Cách tính | Byte/token |
|---|---|---|
| KV chính, encoder (3 lớp Full, nén 2:1) | 3 × 288 / 2 | 432 |
| Indexer K, encoder | 3 × 68 / 2 | 102 |
| KV chính, decoder (1 lớp Full, không nén) | 1 × 288 | 288 |
| Indexer K, decoder | 1 × 68 | 68 |
| **Tổng** | | **890** |

Với 288 = 512 số × 4 bit (256 byte) + 32 byte scale; 68 = 128 số × 4 bit (64 byte) + 4 byte scale. 1 triệu token chỉ còn **0,89 GB**. Con số tự tính này khớp đúng giá trị 890 byte trong phần tóm tắt của bài báo.

So sánh theo bài: **≈ 1/4** của DeepSeek-V4-Flash, **≈ 1/437** của DeepSeek-V1 (67B).

## 3. Ba thừa số để thu nhỏ (mục 2.3 của bài)

| Chiều | Câu hỏi | V4.1 làm gì | Trang |
|---|---|---|---|
| Kích thước mục | Mỗi token lưu bao nhiêu số, mỗi số bao nhiêu bit? | 1 vector 512 số dùng chung cho K, V và mọi head; FP4 | [MLA](mha-gqa-mla.md), [Lượng tử hoá](luong-tu-hoa.md) |
| Chiều chuỗi | Mỗi token có cần một mục riêng không? | Encoder gộp 2 token thành 1 | [Nén KV](nen-kv.md) |
| Chiều lớp | Mỗi lớp có cần cache riêng không? | 40 lớp, chỉ 4 lớp lưu | [CSA2](csa2.md), [Chia sẻ KV](chia-se-kv-giua-lop.md) |

## 4. KV toàn cục và KV cục bộ

V4.1 có hai loại cache:

- **KV toàn cục** (global KV: main KV + indexer K): trải trên toàn bộ ngữ cảnh, lớn dần theo độ dài. Đây là 890 byte/token ở trên.
- **SWA KV** (cục bộ): mỗi lớp giữ 128 token gần nhất trong một **bộ đệm vòng**, kích thước cố định, lưu FP8. Không lớn dần theo độ dài, nhưng có ở cả 40 lớp. Xem [Sliding window](sliding-window-attention.md).

## 5. Ba "tầng" lưu trữ

| Tầng | Chứa gì | Ràng buộc |
|---|---|---|
| HBM (bộ nhớ GPU) | KV của các yêu cầu đang chạy | Dung lượng nhỏ, rất đắt |
| RAM máy chủ (host DRAM) | SWA KV của các phiên đang hoạt động (V4.1: 10% RAM, giữ vài phút) | Trung bình |
| SSD | KV toàn cục để dùng lại về sau ([prefix caching](prefix-caching.md); V4.1 giữ ≥ 72 giờ) | Lớn, nhưng băng thông có hạn |

Xem [Phần cứng GPU](phan-cung-gpu.md) và [SWA Bounded Replay](swa-bounded-replay.md).

## 6. Trong code DeepSeek-V4.1

| Bộ đệm | Kích thước | Lớp nào có |
|---|---|---|
| `window_kv_cache` | (batch, 128, 512) | mọi lớp |
| `compress_kv_cache` | (batch, max_seq_len / m, 512) | chỉ lớp 2, 8, 14, 20 |
| `Indexer.k_cache` | (batch, max_seq_len / m, 128) | chỉ lớp 2, 8, 14, 20 |
| `Compressor.kv_state` | (batch, m, 512) | token lẻ chờ đủ nhóm để nén |

Xem [`Attention.__init__`](../DeepSeek-V4.1-Flash/inference/model.py#L664).

## Xem thêm

- [Prefill và decode](prefill-decode.md) · [Prefix caching](prefix-caching.md) · [CSA2](csa2.md) · [DeepSeek-V4.1 tổng quan](deepseek-v41.md)

## Nguồn

- Pope và cộng sự (2022), *Efficiently Scaling Transformer Inference*: https://arxiv.org/abs/2211.05102
- Kwon và cộng sự (2023), *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM): https://arxiv.org/abs/2309.06180
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, phần tóm tắt, Hình 1(b), mục 2.3, 3.2.1.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (23/81): [Prefill và decode](prefill-decode.md)

⬅️ Bài trước: [Attention sink](attention-sink.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
