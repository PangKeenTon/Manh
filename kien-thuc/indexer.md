# Indexer (bộ chấm điểm chọn top-k)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 36/81** · Chặng 7: Attention thưa và bài báo DeepSeek-V3.2 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Sparse attention](sparse-attention.md) · Bài tiếp: [Giới thiệu bài báo V3.2](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/README.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Indexer là một "attention mini" rất rẻ: nó chấm điểm nhanh mọi mục KV ở xa cho từng query rồi trả về danh sách 512 vị trí điểm cao nhất, để attention chính chỉ phải nhìn những vị trí đó.

**Cần biết trước:** [Sparse attention](sparse-attention.md) · [Attention](attention.md) · [Hàm kích hoạt](ham-kich-hoat.md)
**Liên quan:** [CSA2](csa2.md) · [Indexer phân cấp](hierarchical-sparse-indexer.md) · [Lượng tử hoá](luong-tu-hoa.md)

---

## 1. Công thức

Với query ở vị trí $t$ và mục KV $s$:

$$\text{score}(t, s) = \sum_{h=1}^{32} w_{t,h} \cdot \text{ReLU}\big(q_{t,h} \cdot k_s\big)$$

- $q_{t,h}$: **indexer Query**, 32 head × 128 chiều, tính từ cùng vector nén `qr` (1280 chiều) mà attention chính dùng.
- $k_s$: **indexer Key**, **một** vector 128 chiều cho mỗi mục KV, dùng chung cho mọi head.
- $w_{t,h}$: trọng số của từng head, tính từ trạng thái ẩn của token query (`weights_proj`).
- **ReLU** thay cho softmax: rẻ hơn, và điểm âm (không liên quan) bị cắt về 0.

Sau đó: **top-512** theo điểm, rồi sắp xếp lại theo thứ tự vị trí.

## 2. Vì sao rẻ

| | Attention chính | Indexer |
|---|---|---|
| Số head × chiều | 64 × 512 | 32 × 128 |
| Định dạng | BF16/FP8 | **FP4** (MXFP4) |
| Chuẩn hoá | softmax | ReLU + tổng có trọng số |
| Số mục phải xét | ≤ 640 | toàn bộ (hoặc 16.384 ứng viên) |

## 3. Điểm mới của V4.1: indexer K chiếu từ KV chính

Ở CSA (V4), indexer K có **đường nén riêng** từ trạng thái ẩn. Ở CSA2 (V4.1), indexer K được **chiếu từ chính mục KV chính đã nén**:

```python
k = self.k_norm(self.wk(latent))      # latent = mục KV chính (trước RoPE), 512 → 128
apply_rotary_emb(k[..., -rd:], freqs)
fp4_act_quant(k, fp4_block_size, True)
self.k_cache[...] = k
```

([`Indexer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L544)) Lợi ích: mã đơn giản hơn, huấn luyện hiệu quả hơn, và indexer K có thể được **chia sẻ cùng** KV chính giữa các lớp.

Chi tiết tinh tế: indexer cần mục KV **trước** khi xoay RoPE và lượng tử hoá, nên trong `_compress_kv` indexer được gọi **trước** khi mục KV bị ghi đè bằng bản đã xoay.

## 4. Ai chạy indexer, ai không

| Chế độ lớp ([CSA2](csa2.md)) | Tự tạo indexer K? | Tự chạy indexer? |
|---|---|---|
| Full (lớp 2, 8, 14, 20) | có (`owns_k`) | có |
| Reindex (lớp 24, 28, 32, 36) | không, đọc `shared_attn.index_k` | có, với Query của riêng nó |
| Reuse (các lớp khác) | không | không, dùng lại `shared_attn.topk_idxs` |

## 5. Mặt nạ nhân quả cho mục nén

Một mục nén (gộp m token) chỉ được nhìn khi query đã đi **qua token cuối** của nhóm:

```python
compress_lens = (torch.arange(1, seqlen + 1) // ratio)   # số mục nhìn được ở mỗi vị trí
index_score.masked_fill_(vị_trí >= compress_lens, -inf)
```

## Xem thêm

- [Indexer phân cấp](hierarchical-sparse-indexer.md) · [CSA2](csa2.md) · [Nén KV](nen-kv.md)

## Nguồn

- DeepSeek-AI (2025), *DeepSeek-V3.2* (lightning indexer): https://arxiv.org/abs/2512.02556
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.3.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (37/81): [Giới thiệu bài báo V3.2](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/README.md)

⬅️ Bài trước: [Sparse attention](sparse-attention.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
