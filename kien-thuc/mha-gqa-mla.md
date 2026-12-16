# MHA, MQA, GQA và MLA: các cách tổ chức head để KV nhỏ hơn

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 20/81** · Chặng 4: Transformer · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [RoPE](rope.md) · Bài tiếp: [Attention sink](attention-sink.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Multi-head attention bình thường lưu K, V riêng cho từng head; các biến thể MQA, GQA, MLA cho nhiều head dùng chung K, V (hoặc một vector nén) để KV cache nhỏ hơn nhiều lần.

**Cần biết trước:** [Attention](attention.md) · [KV cache](kv-cache.md)
**Liên quan:** [Nén KV](nen-kv.md) · [RoPE](rope.md)

---

## 1. Bốn kiểu

Giả sử 64 head Query, mỗi head 128 chiều.

| Kiểu | Số head K, V | KV mỗi token mỗi lớp (số lượng số) | Ghi chú |
|---|---|---|---|
| **MHA** (multi-head) | 64 K + 64 V | 2 × 64 × 128 = 16.384 | Transformer gốc |
| **GQA** (grouped-query), 8 nhóm | 8 K + 8 V | 2 × 8 × 128 = 2.048 | LLaMA 2/3, DeepSeek V1 67B |
| **MQA** (multi-query) | 1 K + 1 V | 2 × 128 = 256 | Rẻ nhất nhưng dễ giảm chất lượng |
| **MLA** (DeepSeek-V2/V3) | 1 vector "latent" nén | 512 + 64 = 576 | Chất lượng ngang MHA |

## 2. MLA (Multi-head Latent Attention)

Ý tưởng của DeepSeek-V2 (2024):

1. Nén trạng thái ẩn của token thành một vector **latent** nhỏ $c = x W_{DKV}$ (512 chiều). **Chỉ lưu c** vào cache.
2. Khi cần, "bung" c ra thành K và V của từng head: $k_h = c\, W_{UK,h}$, $v_h = c\, W_{UV,h}$.
3. **Mẹo hấp thụ (absorb):** vì $q_h \cdot k_h = q_h \cdot (c W_{UK,h}) = (q_h W_{UK,h}^\top) \cdot c$, có thể gộp $W_{UK}$ vào phía Query. Khi đó mọi head thực chất so trực tiếp với **cùng một vector c**, giống MQA nhưng với vector lớn hơn và có khả năng biểu diễn như MHA.
4. **RoPE tách rời:** RoPE không "hấp thụ" được, nên thêm một phần nhỏ (64 chiều) mang vị trí, lưu riêng.

## 3. Cách DeepSeek-V4.1 làm

V4.1 (kế thừa V4) đi thẳng tới dạng "sau khi hấp thụ":

```python
self.wkv = Linear(self.dim, self.head_dim)          # 5120 → 512: MỘT vector duy nhất
kv = self.kv_norm(self.wkv(x))                      # dùng làm CẢ Key LẪN Value
q  = self.wq_b(qr).unflatten(-1, (64, 512))         # 64 head Query, mỗi head 512 chiều
```

([`Attention`](../DeepSeek-V4.1-Flash/inference/model.py#L644))

- Mỗi token chỉ có **một vector 512 chiều**, dùng chung cho **mọi head** và cho **cả K lẫn V**.
- 64 trong 512 chiều mang [RoPE](rope.md) (`rope_head_dim = 64`), 448 chiều còn lại mang nội dung.
- Đầu ra attention có 64 × 512 chiều, được chiếu về 5120 qua 8 nhóm (`o_groups = 8`, `o_lora_rank = 1024`).

Đây là chiều **"kích thước mỗi mục"** trong ba chiều giảm KV mà bài báo nêu ở mục 2.3. Cộng với FP4, mỗi mục chỉ còn **288 byte**.

## 4. So sánh qua các đời DeepSeek (byte/token, KV toàn cục)

| Mô hình | Kiểu attention | Byte/token (xấp xỉ) |
|---|---|---|
| DeepSeek V1 67B | GQA 8 nhóm, 95 lớp, BF16 | ~389.000 |
| DeepSeek V2/V3 | MLA | ~70.000 (V3: 61 lớp × 576 × 2 byte) |
| DeepSeek-V4-Flash | CSA + HCA, FP8 | ~3.600 (≈ 4 × V4.1 theo bài) |
| **DeepSeek-V4.1-Flash** | CSA2, FP4 | **890** |

(Số của V1 và V3 tự tính từ cấu hình đã công bố; số của V4 suy từ tỉ lệ trong Hình 1(b) của bài báo V4.1.)

## Xem thêm

- [KV cache](kv-cache.md) · [Nén KV](nen-kv.md) · [CSA2](csa2.md) · [Lịch sử DeepSeek](lich-su-deepseek.md)

## Nguồn

- Shazeer (2019), *Fast Transformer Decoding: One Write-Head is All You Need* (MQA): https://arxiv.org/abs/1911.02150
- Ainslie và cộng sự (2023), *GQA*: https://arxiv.org/abs/2305.13245
- DeepSeek-AI (2024), *DeepSeek-V2*, mục 2.1 (MLA): https://arxiv.org/abs/2405.04434
- DeepSeek-AI (2023), *DeepSeek LLM: Scaling Open-Source Language Models with Longtermism*: https://arxiv.org/abs/2401.02954

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (21/81): [Attention sink](attention-sink.md)

⬅️ Bài trước: [RoPE](rope.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
