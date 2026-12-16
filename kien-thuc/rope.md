# RoPE và YaRN (mã hoá vị trí)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 19/81** · Chặng 4: Transformer · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [FFN và SwiGLU](ffn-swiglu.md) · Bài tiếp: [MHA, GQA, MLA](mha-gqa-mla.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** RoPE cho mô hình biết thứ tự token bằng cách xoay vector Query và Key một góc tỉ lệ với vị trí, để điểm Q·K chỉ phụ thuộc vào khoảng cách giữa hai token; YaRN là mẹo giãn các vòng xoay để dùng được ngữ cảnh dài hơn lúc huấn luyện.

**Cần biết trước:** [Attention](attention.md) · [Vector](vector.md)
**Liên quan:** [Nén KV](nen-kv.md) · [Vision Transformer](vision-transformer.md) (RoPE 2 chiều) · [Lượng tử hoá](luong-tu-hoa.md)

---

## 1. Vấn đề

Công thức attention $\text{softmax}(QK^\top)V$ không biết thứ tự: đảo các token thì kết quả chỉ bị đảo theo. "Chó cắn người" và "người cắn chó" sẽ giống nhau. Cần đưa thông tin vị trí vào.

## 2. Ý tưởng xoay

Ghép mỗi cặp số liền nhau trong vector thành một điểm trên mặt phẳng (hay một số phức). Token ở vị trí $m$ thì xoay mỗi cặp đi góc $m\theta_i$:

$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

**Tính chất then chốt:** tích vô hướng của hai vector đã xoay chỉ phụ thuộc vào **hiệu góc**, tức $(m - n)\theta$:

$$\langle R_m q,\, R_n k \rangle = \langle q,\, R_{n-m}\, k\rangle$$

Mô hình vì thế tự nhiên cảm nhận được **khoảng cách tương đối** giữa hai token.

## 3. Nhiều tốc độ xoay

$$\theta_i = \text{base}^{-2i/d}$$

Cặp đầu xoay nhanh (giống kim giây), cặp cuối xoay rất chậm (giống kim giờ). Kim nhanh phân biệt các token sát nhau, kim chậm phân biệt các token ở xa. `base` (rope_theta) thường là 10.000.

## 4. YaRN: kéo dài ngữ cảnh

Mô hình học ở 64K token, nhưng muốn dùng tới 1 triệu. Các "kim chậm" chưa bao giờ quay đến những góc ứng với vị trí > 64K, nên mô hình sẽ bối rối. YaRN:

- Giữ nguyên các kim nhanh (bước sóng ngắn hơn nhiều so với ngữ cảnh huấn luyện).
- Chia các kim chậm cho một hệ số (`rope_factor = 16`), để 1 triệu vị trí "trông giống" 64K.
- Chuyển tiếp mượt ở giữa, trong dải giữa `beta_fast = 32` và `beta_slow = 1`.

Code: [`precompute_freqs_cis`](../DeepSeek-V4.1-Flash/inference/model.py#L369).

## 5. RoPE trong DeepSeek-V4.1

| Chi tiết | Giá trị |
|---|---|
| Số chiều được xoay | 64 trên 512 (`rope_head_dim`); 448 chiều còn lại không xoay |
| Lớp chỉ có SWA (lớp 0, 1) | base 10.000, không YaRN |
| Lớp có KV nén | base 160.000 (`compress_rope_theta`) + YaRN, ngữ cảnh gốc 65.536 |
| Vị trí của một mục KV nén | vị trí token **đầu tiên** của nhóm |

Chỉ xoay một phần vector là ý tưởng "decoupled RoPE" của [MLA](mha-gqa-mla.md): phần không xoay mang nội dung, phần xoay mang vị trí.

### Xoay ngược đầu ra

Vì K và V dùng chung một vector (đã xoay), đầu ra attention cũng "dính" phần xoay. Code xoay ngược đầu ra theo vị trí của query:

```python
o = sparse_attn(q, kv, ...)
apply_rotary_emb(o[..., -rd:], freqs_cis, True)   # inverse=True
```

### Lượng tử hoá sau khi xoay

Mục 2.4.4: KV được lượng tử hoá FP4 **sau** RoPE, vì RoPE không làm đổi độ dài vector, và lượng tử hoá trước RoPE chỉ tốt hơn rất ít mà lại thêm việc khi decode.

## 6. RoPE 2 chiều cho ảnh

Bộ mã hoá ảnh dùng **2D-RoPE**: một nửa số cặp xoay theo hàng, nửa kia xoay theo cột, nên xử lý được ảnh với kích thước bất kỳ. Xem [Vision Transformer](vision-transformer.md).

## Xem thêm

- [Attention](attention.md) · [MHA/GQA/MLA](mha-gqa-mla.md) · [Nén KV](nen-kv.md)

## Nguồn

- Su và cộng sự (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding*: https://arxiv.org/abs/2104.09864
- Peng và cộng sự (2023), *YaRN: Efficient Context Window Extension of Large Language Models*: https://arxiv.org/abs/2309.00071
- EleutherAI blog, *Rotary Embeddings: A Relative Revolution*: https://blog.eleuther.ai/rotary-embeddings/

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (20/81): [MHA, GQA, MLA](mha-gqa-mla.md)

⬅️ Bài trước: [FFN và SwiGLU](ffn-swiglu.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
