# CED (Causal Encoder-Decoder)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 52/81** · Chặng 8: Attention nén của V4.1 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Hierarchical sparse indexer](hierarchical-sparse-indexer.md) · Bài tiếp: [SWA bounded replay](swa-bounded-replay.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Chia 40 lớp thành 20 lớp "encoder" ở dưới và 20 lớp "decoder" ở trên; KV toàn cục của decoder được chiếu thẳng từ đầu ra của encoder, nên khi đọc một prompt dài chỉ cần chạy encoder, và chi phí prefill giảm gần một nửa.

**Cần biết trước:** [Prefill và decode](prefill-decode.md) · [KV cache](kv-cache.md) · [Chia sẻ KV giữa các lớp](chia-se-kv-giua-lop.md)
**Liên quan:** [CSA2](csa2.md) · [SWA Bounded Replay](swa-bounded-replay.md) · [Tham số kích hoạt](tham-so.md)

---

## 1. Vấn đề

Muốn có KV của lớp 30 cho một token, thông thường phải chạy token đó qua lớp 0 đến 29. Với agent, prompt mới (kết quả công cụ) liên tục được nối thêm, và mỗi token mới đều phải chạy qua **cả 40 lớp** chỉ để tạo KV cache.

## 2. Ý tưởng (công thức 1 của bài báo)

Với mọi lớp decoder $l > L/2$:

$$C^l = H^{L/2}\, W^{KV}_l, \qquad Z^l = H^{L/2}\, W^{Z}_l$$

- $H^{L/2}$: trạng thái ẩn ở **cuối encoder** (sau lớp 19).
- $C^l$: mục KV; $Z^l$: trọng số nén tương ứng (xem [Nén KV](nen-kv.md)).
- Trọng số chiếu $W_l$ **riêng cho từng lớp**.

KV toàn cục của decoder **không phụ thuộc** vào trạng thái ẩn của chính các lớp decoder. Nên khi prefill, chạy prompt qua 20 lớp encoder là đã có đủ KV toàn cục cho cả 40 lớp.

```mermaid
flowchart BT
    P[Prompt dài] --> E[Encoder: lớp 0–19<br/>chạy trên TOÀN BỘ prompt]
    E -->|H_L/2| KV[KV toàn cục của decoder]
    E -->|128 token cuối| D[Decoder: lớp 20–39<br/>chỉ chạy trên 128 token cuối]
    KV --> D
    D --> O[Token đầu tiên]
```

## 3. Phần SWA vẫn tính theo từng lớp

[SWA KV](sliding-window-attention.md) của mỗi lớp decoder vẫn được tính từ **trạng thái ẩn của chính lớp đó**. Bài báo nói thiết kế này giữ được "độ sâu tính toán" của KV cục bộ. Nhưng như vậy, muốn có SWA KV của decoder thì lại phải chạy decoder…

**Giải pháp:** [Decoder SWA Bounded Replay](swa-bounded-replay.md): chỉ chạy decoder trên **128 token cuối** của prompt.

Tổng chi phí prefill với chuỗi dài N:

$$O(N \cdot L) \;\longrightarrow\; O\!\left(N \cdot \tfrac{L}{2} + n_{\text{win}} \cdot \tfrac{L}{2}\right) \approx O\!\left(N \cdot \tfrac{L}{2}\right)$$

## 4. So với YOCO

CED lấy cảm hứng từ **YOCO** (You Only Cache Once): nửa trên dùng chung **một** KV cache do nửa dưới tạo ra. CED cải tiến ở chỗ:

- Mỗi lớp decoder có **phép chiếu riêng** $W_l$ (tăng dung lượng KV).
- Giữ **SWA theo từng lớp** trong decoder (tăng độ sâu tính toán).
- Kết hợp với [CSA2](csa2.md): trong cấu hình thật, chỉ lớp 20 (lớp Full **duy nhất** của decoder) tạo KV từ $H^{L/2}$. Các lớp decoder khác ở chế độ Reindex hoặc Reuse dùng lại KV đó.

> ⚠️ **Lưu ý khi đọc bài báo:** Công thức (1) viết cho **mọi** lớp $l > L/2$, mỗi lớp một $W_l$ riêng. Nhưng khi ghép với CSA2, chỉ lớp Full mới thật sự tính $C^l$. Vì vậy ở V4.1-Flash, "phép chiếu riêng cho từng lớp" thực tế chỉ còn một phép chiếu ở lớp 20. Đây là cách mình đọc cấu hình và code ([`_compress_kv`](../DeepSeek-V4.1-Flash/inference/model.py#L740)); bài báo không nói thẳng điều này.

Theo bài báo, CED giảm gần một nửa tính toán prefill mà chất lượng tương đương mô hình gốc.

## 5. Hệ quả: 8B và 16B

- **Prefill:** phần lớn token chỉ qua encoder, kích hoạt khoảng **8B** tham số mỗi token.
- **Decode:** token mới qua đủ 40 lớp, kích hoạt **16B**.

## 6. ⚠️ "Encoder/decoder" ở đây không giống Transformer 2017

Trong Transformer gốc, encoder nhìn **hai chiều** còn decoder sinh văn bản. Trong CED, **cả hai nửa đều nhân quả** (chỉ nhìn về trước); toàn bộ vẫn là một mô hình sinh văn bản. "Encoder" chỉ có nghĩa là "nửa tạo KV".

## 7. Trong code

Không có lớp nào tên `CED`. Nó thể hiện qua cấu hình:

```json
"kv_source_layers": [2, 8, 14, 20]
```

Lớp 20 là lớp Full **duy nhất** của decoder. Đầu vào của lớp 20 chính là $H^{L/2}$ (chính xác hơn: 4 luồng [mHC](mhc.md) sau lớp 19, được trộn thành một vector rồi chuẩn hóa), nên `self.compressor(x, start_pos)` trong [`_compress_kv`](../DeepSeek-V4.1-Flash/inference/model.py#L740) tính đúng $C^{20} = H^{L/2} W^{KV}_{20}$. Lớp 21 đến 39 đọc KV này qua `shared_attn.compress_kv`.

⚠️ Code mẫu **vẫn chạy cả 40 lớp trên toàn bộ prompt** cho đơn giản. Việc chỉ chạy encoder khi prefill và Bounded Replay là tối ưu của hệ thống phục vụ thật, không có trong code công khai.

## Xem thêm

- [SWA Bounded Replay](swa-bounded-replay.md) · [CSA2](csa2.md) · [Prefill và decode](prefill-decode.md) · [DeepSeek-V4.1 tổng quan](deepseek-v41.md)

## Nguồn

- Sun và cộng sự (2024), *You Only Cache Once: Decoder-Decoder Architectures for Language Models*: https://arxiv.org/abs/2405.05254
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.2 (công thức 1), 3.2.2.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (53/81): [SWA bounded replay](swa-bounded-replay.md)

⬅️ Bài trước: [Hierarchical sparse indexer](hierarchical-sparse-indexer.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
