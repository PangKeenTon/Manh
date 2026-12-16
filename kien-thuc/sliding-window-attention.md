# Sliding Window Attention (SWA, attention cửa sổ trượt)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 34/81** · Chặng 7: Attention thưa và bài báo DeepSeek-V3.2 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Cân bằng tải](can-bang-tai.md) · Bài tiếp: [Sparse attention](sparse-attention.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Mỗi token chỉ nhìn một số cố định token gần nhất (ở DeepSeek-V4.1 là 128), nên bộ nhớ và tính toán không tăng theo độ dài ngữ cảnh; đổi lại nó không trực tiếp thấy được thông tin xa.

**Cần biết trước:** [Attention](attention.md) · [KV cache](kv-cache.md)
**Liên quan:** [Sparse attention](sparse-attention.md) · [SWA Bounded Replay](swa-bounded-replay.md) · [CED](ced.md)

---

## 1. Cách hoạt động

Token ở vị trí $i$ chỉ được attention tới các vị trí trong $[i - n_{\text{win}} + 1,\ i]$. Với $n_{\text{win}} = 128$, token thứ 1.000.000 chỉ nhìn token 999.873 đến 1.000.000.

- **Bộ nhớ:** mỗi lớp chỉ giữ 128 mục KV, dù ngữ cảnh dài bao nhiêu.
- **Tính toán:** mỗi token chỉ so 128 cặp.

## 2. Bộ đệm vòng (ring buffer)

Không cần dời dữ liệu: token ở vị trí $p$ được ghi vào ô $p \bmod 128$, đè lên token cũ nhất.

```python
self.window_kv_cache[:bsz, start_pos % win] = kv.squeeze(1)    # decode: ghi 1 ô
```

([`Attention._window_kv`](../DeepSeek-V4.1-Flash/inference/model.py#L701); danh sách ô được nhìn: [`get_window_topk_idxs`](../DeepSeek-V4.1-Flash/inference/model.py#L410).)

## 3. Tầm nhìn tích luỹ qua các lớp

Ở lớp 1, token nhìn được 128 token. Nhưng mỗi token đó ở lớp 1 đã mang thông tin của 128 token trước nó, nên sang lớp 2 tầm nhìn gián tiếp là ~256… Qua $L$ lớp, **tầm nhìn lý thuyết** là $L \times n_{\text{win}}$. Với 40 lớp: 5120 token.

Hệ quả quan trọng: muốn **tái tạo chính xác** SWA KV của mọi lớp tại một vị trí, phải chạy lại $L \times n_{\text{win}}$ token. Đây là lý do có [SWA Bounded Replay](swa-bounded-replay.md). Bài báo dẫn nghiên cứu cho thấy tầm nhìn **thực tế** của SWA nhỏ hơn nhiều so với lý thuyết.

## 4. SWA trong DeepSeek-V4.1

| Lớp | SWA | Attention toàn cục |
|---|---|---|
| 0, 1 | có | **không** (chỉ SWA) |
| 2 đến 39 | có | có ([CSA2](csa2.md)) |
| 3 khối DSpark | có | không |

Bài báo mô tả DeepSeek-V4 như "một bộ khung xử lý cục bộ bằng SWA, cộng thêm ngữ cảnh toàn cục đã nén". V4.1 giữ gần nguyên phần SWA và tập trung đơn giản hoá phần toàn cục.

- SWA KV lưu **FP8**, vì nhạy với sai số hơn KV toàn cục.
- Trong [CED](ced.md), SWA KV của decoder vẫn được tính từ chính các lớp decoder, chứ không chiếu từ encoder như KV toàn cục.
- SWA KV **không** được lưu vào cache lưu bền trên SSD (xem [Prefix caching](prefix-caching.md)).

## 5. Ghép SWA với KV toàn cục

```python
kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)           # 128 gần
kv = torch.cat([kv, compress_kv], dim=1)                            # + KV toàn cục
topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)           # + top-512
```

Một lần attention xử lý cả hai nguồn.

## Xem thêm

- [Sparse attention](sparse-attention.md) · [SWA Bounded Replay](swa-bounded-replay.md) · [CSA2](csa2.md)

## Nguồn

- Beltagy và cộng sự (2020), *Longformer*: https://arxiv.org/abs/2004.05150
- Jiang và cộng sự (2023), *Mistral 7B* (SWA với bộ đệm vòng): https://arxiv.org/abs/2310.06825
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 1, 2.2, 3.2.2.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (35/81): [Sparse attention](sparse-attention.md)

⬅️ Bài trước: [Cân bằng tải](can-bang-tai.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
