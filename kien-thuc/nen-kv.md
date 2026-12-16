# Nén KV theo chiều chuỗi (compressor)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 48/81** · Chặng 8: Attention nén của V4.1 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Định tuyến theo nhóm](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/dinh-tuyen-theo-nhom.md) · Bài tiếp: [CSA2](csa2.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Gộp mỗi nhóm m token liên tiếp thành **một** mục KV bằng trung bình có trọng số học được; KV cache theo chiều dài giảm m lần. Ở DeepSeek-V4.1, encoder dùng m = 2, decoder dùng m = 1 (không nén).

**Cần biết trước:** [KV cache](kv-cache.md) · [Softmax](softmax.md)
**Liên quan:** [CSA2](csa2.md) · [Indexer](indexer.md) · [RoPE](rope.md)

---

## 1. Công thức

Mỗi token $i$ tạo hai vector từ trạng thái ẩn $H_i$:

$$C_i = H_i W^{KV} \;(\text{nội dung}), \qquad Z_i = H_i W^{Z} \;(\text{điểm gộp})$$

Với nhóm $g$ gồm m token liên tiếp:

$$\text{KV}_g = \text{RMSNorm}\Big(\sum_{i \in g} \text{softmax}_{i \in g}(Z_i) \odot C_i\Big)$$

Softmax tính **theo từng chiều riêng** (⊙), nên mỗi chiều tự quyết token nào trong nhóm quan trọng hơn.

### Ví dụ (m = 2, vector 2 chiều)

```
C₁ = [4, 0],  Z₁ = [1, 0]
C₂ = [0, 2],  Z₂ = [0, 0]
softmax theo chiều 1: [e¹, e⁰]/(e¹+e⁰) = [0.73, 0.27]
softmax theo chiều 2: [e⁰, e⁰]/2      = [0.50, 0.50]
KV = [0.73×4 + 0.27×0,  0.5×0 + 0.5×2] = [2.92, 1.0]   (rồi RMSNorm)
```

## 2. CSA (V4) và CSA2 (V4.1)

| | CSA (DeepSeek-V4) | CSA2 (DeepSeek-V4.1) |
|---|---|---|
| Mỗi mục lấy từ | **2m** token, các nhóm **chồng lên nhau** | **m** token, **không chồng** |
| Mã hoá vị trí tuyệt đối trong nhóm | có | **bỏ** |
| Indexer K | đường nén riêng | chiếu từ KV chính |
| Phối hợp | CSA xen với HCA (Heavily Compressed Attention, nén mạnh hơn nhiều) | chỉ dùng CSA2 |

Bài báo cho biết các đơn giản hoá này làm mã đơn giản hơn và huấn luyện hiệu quả hơn.

## 3. Khi sinh từng token (decode)

Một mục nén chỉ ra đời khi đủ m token. Token lẻ được giữ lại:

```python
slot = start_pos % ratio
self.kv_state[:bsz, slot]    = kv          # lưu token vào nhóm đang chờ
self.score_state[:bsz, slot] = score
if (start_pos + 1) % ratio == 0:            # vừa đủ nhóm thì gộp
    kv = (self.kv_state * self.score_state.softmax(dim=1)).sum(dim=1)
```

([`Compressor.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L458)) Khi m = 1: không cần gộp, `return self.norm(self.wkv(x))`.

## 4. Vị trí của mục nén

Mục nén của nhóm $j$ được gán vị trí của token **đầu tiên** trong nhóm ($j \times m$) khi xoay [RoPE](rope.md). Các lớp có KV nén dùng `compress_rope_theta = 160000` thay cho 10.000.

## 5. Vì sao encoder nén mà decoder không

Bài báo không giải thích trực tiếp. Có thể hiểu: encoder có 3 lớp Full, mỗi lớp nén 2:1; decoder chỉ có 1 lớp Full, giữ độ phân giải đầy đủ cho các lớp gần đầu ra. Về dung lượng, 3 lớp nén 2:1 tốn 1,5 "mục" mỗi token, còn 1 lớp không nén tốn 1 "mục".

## Xem thêm

- [CSA2](csa2.md) · [KV cache](kv-cache.md) · [Indexer](indexer.md)

## Nguồn

- DeepSeek-AI (2026), *DeepSeek-V4: Towards highly efficient million-token context intelligence*, arXiv:2606.19348 (CSA, HCA).
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.3.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (49/81): [CSA2](csa2.md)

⬅️ Bài trước: [Định tuyến theo nhóm](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/dinh-tuyen-theo-nhom.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
