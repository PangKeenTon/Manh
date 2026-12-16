# Attention (cơ chế chú ý)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 15/81** · Chặng 4: Transformer · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Transformer](transformer.md) · Bài tiếp: [Residual](residual.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Mỗi token tạo một câu hỏi (Query), mọi token khác giơ một nhãn (Key); điểm khớp Q·K qua softmax thành trọng số, rồi token lấy trung bình có trọng số các nội dung (Value). Nhờ vậy mỗi token gom được thông tin cần thiết từ ngữ cảnh.

**Cần biết trước:** [Vector](vector.md) · [Ma trận](ma-tran.md) · [Softmax](softmax.md)
**Trang này là nền cho:** [KV cache](kv-cache.md) · [MHA/GQA/MLA](mha-gqa-mla.md) · [Sliding window](sliding-window-attention.md) · [Sparse attention](sparse-attention.md) · [CSA2](csa2.md)

---

## 1. Trực giác

Trong câu "Con mèo ngồi trên tấm thảm vì **nó** mệt", để hiểu "nó" là gì, bạn liếc lại "mèo". Attention là cơ chế cho phép token "nó" tự học cách liếc lại đúng chỗ.

## 2. Ba vector Q, K, V

Với mỗi token có vector trạng thái $x$, nhân với ba ma trận học được:

$$q = x W_Q, \quad k = x W_K, \quad v = x W_V$$

- **Query (q):** "tôi đang tìm thông tin gì?"
- **Key (k):** "tôi chứa loại thông tin gì?" (giống nhãn trên ngăn tủ)
- **Value (v):** "nội dung tôi đưa ra nếu được chọn"

## 3. Công thức (scaled dot-product attention)

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V$$

Từng bước cho một token query:

1. **Điểm:** $s_j = q \cdot k_j$ với mọi token $j$ (tích vô hướng, xem [Vector](vector.md)).
2. **Chia cho $\sqrt{d}$:** với d chiều, tích vô hướng có độ lớn cỡ $\sqrt{d}$; chia đi để softmax không quá "nhọn". (`softmax_scale = head_dim ** -0.5` trong code.)
3. **Softmax:** $a_j = \text{softmax}(s)_j$, các trọng số dương cộng lại bằng 1.
4. **Trộn:** $o = \sum_j a_j v_j$.

### Ví dụ có số (2 chiều, 3 token)

```
q (của "nó")  = [1, 0]
k("mèo") = [2, 0]   → s = 2
k("thảm")= [0, 1]   → s = 0
k("vì")  = [0.5, 0] → s = 0.5
chia √2:   [1.41, 0, 0.35]
softmax:   [0.63, 0.15, 0.22]
v("mèo") = [10, 0], v("thảm") = [0, 10], v("vì") = [1, 1]
o = 0.63×[10,0] + 0.15×[0,10] + 0.22×[1,1] = [6.52, 1.72]
```

Đầu ra của "nó" giờ chứa phần lớn thông tin của "mèo".

## 4. Mặt nạ nhân quả (causal mask)

Mô hình sinh văn bản không được "nhìn trộm" token tương lai. Đặt điểm của mọi token phía sau bằng −∞ thì sau softmax chúng có trọng số 0. Mọi lớp của DeepSeek-V4.1 đều nhân quả.

## 5. Nhiều head (multi-head attention)

Thay vì một bộ Q, K, V, dùng nhiều bộ nhỏ chạy song song, gọi là các **head**. Mỗi head học một kiểu quan hệ khác nhau (head theo dõi chủ ngữ, head nhìn từ ngay trước, head theo dõi ngoặc…). Đầu ra các head được ghép lại rồi nhân với ma trận $W_O$.

DeepSeek-V4.1: **64 head**, mỗi head 512 chiều; đầu ra chiếu theo 8 nhóm (xem [Ma trận](ma-tran.md#6-ma-trận-khối-chéo-block-diagonal-và-phép-chiếu-theo-nhóm)).

## 6. Chi phí

- **Tính toán:** mỗi token so với mọi token trước nên tổng chi phí tỉ lệ với $N^2$ (N = độ dài chuỗi). Với N = 1 triệu là 10¹² cặp, mỗi lớp, mỗi head.
- **Bộ nhớ:** phải giữ K, V của mọi token cũ, gọi là [KV cache](kv-cache.md).

Có ba hướng giảm chi phí, và DeepSeek-V4.1 dùng cả ba:

| Hướng | Ý tưởng | Trang |
|---|---|---|
| Nhìn ít token hơn | Chỉ nhìn cửa sổ gần, hoặc chỉ top-k token quan trọng | [Sliding window](sliding-window-attention.md), [Sparse attention](sparse-attention.md) |
| Mỗi token lưu ít hơn | Dùng chung K, V giữa các head; nén nhiều token thành một | [MHA/GQA/MLA](mha-gqa-mla.md), [Nén KV](nen-kv.md) |
| Ít lớp lưu hơn | Các lớp dùng chung KV | [Chia sẻ KV giữa các lớp](chia-se-kv-giua-lop.md), [CSA2](csa2.md) |

## 7. Attention trong DeepSeek-V4.1

Mỗi lớp attention của V4.1 ghép **hai nguồn** KV rồi tính **một lần** attention:

```python
kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)        # 128 token gần nhất
compress_kv, compress_idxs = self._compress_kv(x, qr, ...)       # top-512 mục KV xa đã nén
kv = torch.cat([kv, compress_kv], dim=1)
topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
```

([`Attention.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L766)) Các điểm đặc biệt:

- **K và V là cùng một vector** 512 chiều (kiểu [MLA](mha-gqa-mla.md)).
- Có thêm **[attention sink](attention-sink.md)** học được ở mẫu số của softmax.
- Hàm `sparse_attn` chỉ "gom" các vị trí có trong `topk_idxs`, tính theo kiểu [FlashAttention](flash-attention.md).
- Sau attention, đầu ra bị **xoay ngược RoPE** (`apply_rotary_emb(..., inverse=True)`), vì V cũng mang phần đã xoay (xem [RoPE](rope.md)).

## Xem thêm

- [Attention sink](attention-sink.md) · [FlashAttention](flash-attention.md) · [KV cache](kv-cache.md) · [CSA2](csa2.md)

## Nguồn

- Vaswani và cộng sự (2017), *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- 3Blue1Brown, *Attention in transformers, visually explained*: https://www.3blue1brown.com/lessons/attention
- Jay Alammar, *The Illustrated Transformer*: https://jalammar.github.io/illustrated-transformer/

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (16/81): [Residual](residual.md)

⬅️ Bài trước: [Transformer](transformer.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
