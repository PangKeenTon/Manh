# Sparse attention (attention thưa)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 35/81** · Chặng 7: Attention thưa và bài báo DeepSeek-V3.2 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Sliding window attention](sliding-window-attention.md) · Bài tiếp: [Indexer](indexer.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Thay vì để mỗi token so với **mọi** token trước, ta dùng một bộ chấm điểm rẻ ([indexer](indexer.md)) để chọn ra vài trăm vị trí quan trọng nhất (top-k), rồi chỉ tính attention thật trên những vị trí đó.

**Cần biết trước:** [Attention](attention.md) · [KV cache](kv-cache.md)
**Liên quan:** [Indexer](indexer.md) · [Sliding window](sliding-window-attention.md) · [CSA2](csa2.md) · [Indexer phân cấp](hierarchical-sparse-indexer.md)

---

## 1. Vì sao "thưa" là hợp lý

Quan sát thực tế: với mỗi query, trọng số attention thường dồn vào một số ít token; phần lớn token khác nhận trọng số gần 0. Nếu đoán trước được token nào quan trọng, bỏ qua phần còn lại hầu như không làm sai kết quả.

## 2. Các kiểu thưa

| Kiểu | Chọn vị trí thế nào | Ví dụ |
|---|---|---|
| Cố định | Theo mẫu định sẵn (cửa sổ, mỗi k token một lần…) | [SWA](sliding-window-attention.md), Longformer |
| Theo khối | Chọn các khối token có điểm tóm tắt cao | NSA, MoBA |
| **Theo nội dung, từng token** | Một mô-đun nhỏ chấm điểm mọi vị trí, chọn top-k | **DSA** của DeepSeek-V3.2, CSA/CSA2 |

## 3. DeepSeek Sparse Attention (DSA), từ V3.2

1. **Lightning indexer** chấm điểm mọi token trước đó bằng công thức rẻ (vài head nhỏ, ReLU, số FP8):
   $$I_{t,s} = \sum_{j} w_{t,j}\, \text{ReLU}(q_{t,j} \cdot k_s)$$
2. Chọn **top-k** vị trí điểm cao nhất (V3.2: k = 2048).
3. Attention chính chỉ chạy trên k vị trí đó.

Chi phí attention chính giảm từ $O(N^2)$ xuống $O(N \cdot k)$. Indexer vẫn là $O(N^2)$, nhưng với hằng số rất nhỏ.

## 4. Sparse attention trong DeepSeek-V4.1

| Chi tiết | V4.1 |
|---|---|
| Đối tượng được chọn | Các mục **KV đã nén** (encoder: 1 mục cho 2 token; decoder: 1 mục cho 1 token) |
| k | **512** (`index_topk`) |
| Cộng thêm | 128 token gần nhất qua [SWA](sliding-window-attention.md), luôn được nhìn |
| Chọn lại ở mỗi lớp? | Không: chỉ lớp Full và Reindex chọn, lớp Reuse dùng lại (xem [CSA2](csa2.md)) |
| Indexer ở tầng sâu | Chỉ chấm điểm trong 16.384 ứng viên (xem [Indexer phân cấp](hierarchical-sparse-indexer.md)) |
| Huấn luyện | Học thưa **ngay từ đầu** ở 64K token, không có giai đoạn khởi động bằng attention dày |

Mỗi query attention tới tối đa **128 + 512 = 640** mục, dù ngữ cảnh là 1 triệu token.

## 5. Trong code

- Chọn: [`Indexer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L527) trả về `topk_idxs` (−1 = không có).
- Tính: [`sparse_attn`](../DeepSeek-V4.1-Flash/inference/kernel.py#L392) gom KV theo `topk_idxs`, tính kiểu [FlashAttention](flash-attention.md).
- Bản sản xuất dùng kernel TopK của thư viện **DeepSelect**.

## Xem thêm

- [Indexer](indexer.md) · [CSA2](csa2.md) · [Indexer phân cấp](hierarchical-sparse-indexer.md)

## Nguồn

- DeepSeek-AI (2025), *DeepSeek-V3.2* (DSA): https://arxiv.org/abs/2512.02556 · mã: https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
- Yuan và cộng sự (2025), *Native Sparse Attention (NSA)*: https://arxiv.org/abs/2502.11089
- Child và cộng sự (2019), *Generating Long Sequences with Sparse Transformers*: https://arxiv.org/abs/1904.10509
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.3.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (36/81): [Indexer](indexer.md)

⬅️ Bài trước: [Sliding window attention](sliding-window-attention.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
