# CSA2 (Compressed Sparse Attention 2)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 49/81** · Chặng 8: Attention nén của V4.1 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Nén KV](nen-kv.md) · Bài tiếp: [Chia sẻ KV giữa các tầng](chia-se-kv-giua-lop.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** CSA2 là cơ chế attention toàn cục của DeepSeek-V4.1: KV được nén, mỗi query chỉ nhìn top-512 mục do indexer chọn, và quan trọng nhất là **nhiều lớp dùng chung một KV cache** theo ba chế độ Full, Reindex, Reuse. Nhờ vậy 40 lớp chỉ cần lưu KV toàn cục ở 4 lớp.

**Cần biết trước:** [Nén KV](nen-kv.md) · [Sparse attention](sparse-attention.md) · [Indexer](indexer.md) · [Sliding window](sliding-window-attention.md)
**Liên quan:** [Chia sẻ KV giữa các lớp](chia-se-kv-giua-lop.md) · [Indexer phân cấp](hierarchical-sparse-indexer.md) · [CED](ced.md) · [KV cache](kv-cache.md)

---

## 1. Ba chiều giảm KV, gộp cả ba

Mục 2.3 của bài báo chia việc giảm KV thành **ba chiều nhân với nhau**:

1. **Kích thước mỗi mục:** một vector 512 chiều dùng chung cho mọi head, kiểu [MLA](mha-gqa-mla.md), lưu FP4.
2. **Chiều chuỗi:** gộp m token thành một mục ([Nén KV](nen-kv.md)).
3. **Chiều lớp:** các lớp dùng lại cache và lựa chọn của nhau. **Đây là cái mới.**

Theo bài báo, các phương pháp trước chỉ khai thác một phần: IndexCache chỉ dùng lại chỉ số top-k (không tiết kiệm KV), YOIO dùng chung định tuyến cho cả mạng (hạn chế chất lượng), HySparse vẫn giữ các lớp attention đầy đủ. CSA2 kết hợp cả ba chiều.

## 2. Ba chế độ

Mỗi lớp CSA2 được gán **cố định** một chế độ:

| Chế độ | KV chính + indexer K | Chỉ số top-k | Lớp nào |
|---|---|---|---|
| **Full** | **tự tạo và lưu** | tự chấm điểm | 2, 8, 14, 20 |
| **Reindex** | mượn của lớp Full gần nhất | **tự chấm điểm lại** bằng indexer Query riêng | 24, 28, 32, 36 |
| **Reuse** | mượn | **mượn** của lớp Full/Reindex gần nhất | tất cả lớp còn lại từ 3 đến 39 |

**Ở cả ba chế độ**, mỗi lớp vẫn tự tính **Query chính** và **SWA KV** riêng. Tức là mỗi lớp vẫn "hỏi" theo cách riêng và vẫn nhìn 128 token gần theo trạng thái của chính nó; chỉ phần "kho ký ức xa" là dùng chung.

```mermaid
flowchart LR
    F[Full: tạo KV + indexer K + top-k] -->|KV, indexer K| R1[Reindex: top-k mới]
    F -->|KV, top-k| U1[Reuse]
    R1 -->|top-k| U2[Reuse]
    F -->|KV| U2
```

## 3. Bản đồ 40 lớp

```
Encoder (m = 2):
 0  1 | 2  3  4  5  6  7 | 8  9 10 11 12 13 |14 15 16 17 18 19
 S  S | F  U  U  U  U  U | F  U  U  U  U  U | F  U  U  U  U  U
Decoder (m = 1):
20 21 22 23 |24 25 26 27 |28 29 30 31 |32 33 34 35 |36 37 38 39
 F  U  U  U | R  U  U  U | R  U  U  U | R  U  U  U | R  U  U  U

S = chỉ SWA   F = Full   R = Reindex   U = Reuse
```

Theo mục 4.2.1 của bài: 18 lớp encoder chia 3 nhóm 6 lớp (1 Full + 5 Reuse); 20 lớp decoder chia 5 nhóm 4 lớp (nhóm đầu 1 Full + 3 Reuse; 4 nhóm sau 1 Reindex + 3 Reuse).

## 4. Lợi ích

- **Bộ nhớ:** chỉ 4 lớp Full lưu KV toàn cục và indexer K, tổng 890 byte/token (cách tính ở [KV cache](kv-cache.md)).
- **Tính toán:** chỉ 8 trên 38 lớp chạy indexer; lớp Reuse bỏ qua toàn bộ việc chấm điểm.
- **Linh hoạt:** lớp Reindex cho phép tầng sâu chọn mục khác tầng nông mà không tốn thêm bộ nhớ.

## 5. Kết hợp với CED

Lớp Full của decoder (lớp 20) tạo KV từ trạng thái ẩn ở cuối encoder, $H_{L/2}$. Xem [CED](ced.md).

## 6. Trong code

**Cấu hình** ([`config.json`](../DeepSeek-V4.1-Flash/inference/config.json)):

```json
"kv_source_layers":    [2, 8, 14, 20],
"index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36],
"compress_ratios":     [0, 0, 2, 2, ..., 2, 1, 1, ..., 1, 0, 0, 0]
```

**"Hộp thư" chung** ([`SharedAttentionRuntime`](../DeepSeek-V4.1-Flash/inference/model.py#L1169)): các lớp chạy theo thứ tự, lớp nguồn ghi vào trước khi lớp sau đọc ra, nên mỗi thứ chỉ cần một ô:

```python
class SharedAttentionRuntime:
    compress_kv   # KV chính, do lớp Full ghi
    index_k       # indexer K, do lớp Full ghi
    topk_idxs     # chỉ số top-k, do lớp Full hoặc Reindex ghi
    candidates    # danh sách ứng viên, do lớp 20 ghi
```

**Chọn đường đi** ([`_compress_topk_idxs`](../DeepSeek-V4.1-Flash/inference/model.py#L723)):

```python
if not self.is_index_source:
    return shared_attn.topk_idxs          # Reuse
idxs = self.indexer(x, qr, latent, ...)   # Full hoặc Reindex
shared_attn.topk_idxs = idxs
```

## 7. Huấn luyện CSA2

Khó ở chỗ lớp nguồn và lớp dùng lại có thể nằm trên hai GPU khác nhau trong pipeline. DeepSeek dùng shadow indexer, mở rộng gói dữ liệu pipeline và quản lý trạng thái chia sẻ theo micro-batch (xem [Song song hoá](song-song-hoa.md)).

## Xem thêm

- [Chia sẻ KV giữa các lớp](chia-se-kv-giua-lop.md) · [Indexer phân cấp](hierarchical-sparse-indexer.md) · [CED](ced.md) · [DeepSeek-V4.1 tổng quan](deepseek-v41.md)

## Nguồn

- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.3, 2.3.1, 3.1.2, 4.2.1, Hình 3 và 4.
- Bai và cộng sự (2026), *IndexCache: Accelerating sparse attention via cross-layer index reuse*, arXiv:2603.12201.
- Sun và cộng sự (2026), *You Only Index Once: Cross-layer sparse attention with shared routing*, arXiv:2606.06467.
- Gao và cộng sự (2026), *HySparse*, arXiv:2602.03560.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (50/81): [Chia sẻ KV giữa các tầng](chia-se-kv-giua-lop.md)

⬅️ Bài trước: [Nén KV](nen-kv.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
