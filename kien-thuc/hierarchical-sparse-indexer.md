# Hierarchical Sparse Indexer (indexer phân cấp)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 51/81** · Chặng 8: Attention nén của V4.1 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Chia sẻ KV giữa các tầng](chia-se-kv-giua-lop.md) · Bài tiếp: [CED](ced.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Lớp 20 chấm điểm toàn bộ ngữ cảnh một lần và lập "danh sách ứng viên" 16.384 vị trí; các lớp Reindex sâu hơn chỉ chấm điểm trong danh sách đó, nên chi phí của chúng không còn tăng theo độ dài ngữ cảnh.

**Cần biết trước:** [Indexer](indexer.md) · [CSA2](csa2.md)

---

## 1. Vấn đề còn lại sau CSA2

[CSA2](csa2.md) đã giảm số lớp chạy indexer xuống 8. Nhưng mỗi indexer còn lại vẫn phải chấm điểm **mọi** vị trí trong ngữ cảnh. Ở decoder không nén, đó là 1 triệu điểm cho mỗi query ở mỗi lớp Reindex.

## 2. Hai cấp

**Cấp 1 (lớp 20, Full)** cho mỗi query:

1. Chấm điểm **mọi** vị trí, chọn top-512 cho attention của chính nó.
2. Chia vị trí thành **khối 8** liên tiếp. **Điểm khối = điểm lớn nhất** trong khối.
3. Chọn **2048 khối** điểm cao nhất, tức 2048 × 8 = **16.384 vị trí ứng viên**.
4. Khối chứa vị trí mới nhất (thường chưa đủ 8) **luôn được giữ**, để không bị một khối cũ đầy đủ chiếm chỗ.

**Cấp 2 (lớp 24, 28, 32, 36, Reindex)**: chấm điểm bằng indexer Query **của riêng lớp**, nhưng **chỉ trên 16.384 ứng viên**, rồi tự chọn top-512.

Danh sách ứng viên dùng chung, nhưng lựa chọn cuối cùng mỗi lớp khác nhau.

## 3. Lợi ích có số

| Ngữ cảnh | Lớp 20 chấm | Mỗi lớp Reindex chấm |
|---|---|---|
| 64K | 65.536 | 16.384 |
| 256K | 262.144 | 16.384 |
| 1M | 1.000.000 | 16.384 (giảm ~61 lần) |

## 4. Chỉ dùng ở decoder, đưa vào khi hậu huấn luyện

- Bài báo nhận xét: trong decoder, thông tin từ indexer nông có thể dùng để giới hạn indexer sâu **mà không cần thêm trạng thái nào**.
- Cơ chế được đưa vào trong **hậu huấn luyện** và áp dụng **giống hệt** khi huấn luyện và khi chạy, nên các indexer sâu được tối ưu đúng trong vùng tìm kiếm mà chúng sẽ dùng.

## 5. Trong code

[`select_candidate_blocks`](../DeepSeek-V4.1-Flash/inference/model.py#L584):

```python
scores = F.pad(logits, (0, -width % block_size), value=-inf)          # đệm cho đủ khối
scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)          # điểm khối = max
last = (compress_lens - 1) // block_size
scores = scores.masked_fill(arange(num_blocks) == last, inf)          # giữ khối mới nhất
top = scores.topk(min(topk_blocks, num_blocks), dim=-1)               # 2048 khối
keep = zeros_like(scores, bool).scatter_(-1, top.indices, top.values > -inf)
return keep.repeat_interleave(block_size, dim=-1)[..., :width]        # mặt nạ theo vị trí
```

Trong [`Indexer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L570):

```python
if self.is_candidate_source:      # lớp 20
    shared_attn.candidates = select_candidate_blocks(index_score, ...)
elif self.uses_candidates:        # các lớp sau lớp 20
    index_score = index_score.masked_fill(~shared_attn.candidates, -inf)
```

⚠️ Code mẫu vẫn tính điểm cho mọi vị trí rồi mới **che** những vị trí ngoài danh sách. Kết quả đúng, nhưng chưa tiết kiệm tính toán như hệ thống thật (vốn chỉ tính trên ứng viên).

## Xem thêm

- [Indexer](indexer.md) · [CSA2](csa2.md) · [Sparse attention](sparse-attention.md)

## Nguồn

- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.3.2 và Hình 5.
- Xu và cộng sự (2026), về tỉa thưa indexer theo khối (được bài báo dẫn là ý tưởng trước đó).

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (52/81): [CED](ced.md)

⬅️ Bài trước: [Chia sẻ KV giữa các tầng](chia-se-kv-giua-lop.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
