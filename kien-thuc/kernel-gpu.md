# Kernel GPU, gộp kernel và TileLang

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 26/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Phần cứng GPU](phan-cung-gpu.md) · Bài tiếp: [Flash attention](flash-attention.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Kernel là một chương trình nhỏ chạy trên GPU; mỗi lần khởi chạy kernel và mỗi lần đọc ghi bộ nhớ đều tốn thời gian, nên các đội như DeepSeek "gộp" nhiều bước vào ít kernel nhất có thể.

**Cần biết trước:** [Phần cứng GPU](phan-cung-gpu.md)
**Liên quan:** [FlashAttention](flash-attention.md) · [mHC](mhc.md) · [Lượng tử hoá](luong-tu-hoa.md)

---

## 1. Kernel là gì

Khi PyTorch chạy `y = x @ W`, nó gọi một kernel nhân ma trận trên GPU: hàng nghìn luồng (thread) chạy song song, mỗi luồng tính một phần. Mỗi phép như cộng, nhân, softmax, norm… thường là một kernel riêng.

## 2. Vì sao cần gộp (kernel fusion)

Chuỗi `y = RMSNorm(x)` rồi `z = Linear(y)`, nếu là 2 kernel riêng:

1. Kernel 1 đọc x từ HBM, tính, **ghi y ra HBM**.
2. Kernel 2 **đọc y từ HBM**, tính, ghi z.

Gộp lại thì y chỉ nằm trong bộ nhớ nhanh trên chip, không phải ghi ra rồi đọc lại. Với tác vụ bị giới hạn bởi bộ nhớ, đây là khác biệt rất lớn.

## 3. DeepSeek-V4.1 gộp những gì (mục 3.2)

| Kernel gộp | Thư viện | Làm gì |
|---|---|---|
| fused-RoPE-attention-RoPE-cast | FlashMLA | Xoay RoPE, tính attention, xoay ngược, đổi kiểu số trong một kernel |
| **Mega-mHC** | DeepGEMM | Cập nhật residual + trộn đầu vào + dự đoán hệ số mHC + norm + đổi sang FP8 (xem [mHC](mhc.md)) |
| Mega-Gate, Mega-MoE | DeepGEMM | Định tuyến và tính các expert |
| TopK | DeepSelect | Chọn top-k cho [sparse attention](sparse-attention.md) và lấy mẫu |
| Các kernel khác | TileKernels | |

Kết quả: lớp ở chế độ Reuse chỉ cần **15 kernel khi prefill, 11 kernel khi decode**.

### Ví dụ Mega-mHC

Bản mHC cũ dùng nhiều kernel nối tiếp, đọc ghi tổng cộng $(4n+4)d$ giá trị cho mỗi token. Mega-mHC với **Single-Pass mHC** chỉ đọc luồng residual một lần và ghi một lần, $(2n+2)d$, đúng bằng giới hạn lý thuyết, tức giảm một nửa.

## 4. TileLang

Code mẫu viết kernel bằng **TileLang**, một ngôn ngữ nhúng trong Python để viết kernel theo từng "ô" (tile) dữ liệu:

```python
@tilelang.jit
def sparse_attn_kernel(h, d, scale):
    @T.prim_func
    def kernel_(q, kv, o, attn_sink, topk_idxs):
        with T.Kernel(m, b, threads=256) as (bx, by):
            q_shared = T.alloc_shared((h, d), BF16)   # bộ nhớ nhanh trên chip
            ...
            T.gemm(q_shared, kv_shared, acc_s, transpose_B=True)
```

Các file kernel: [`kernel.py`](../DeepSeek-V4.1-Flash/inference/kernel.py), gồm lượng tử hoá FP8/FP4, nhân ma trận FP8/FP4, sparse attention, Sinkhorn của mHC.

## Xem thêm

- [FlashAttention](flash-attention.md) · [mHC](mhc.md) · [Phần cứng GPU](phan-cung-gpu.md)

## Nguồn

- TileLang: https://github.com/tile-ai/tilelang
- DeepGEMM: https://github.com/deepseek-ai/DeepGEMM · FlashMLA: https://github.com/deepseek-ai/FlashMLA · TileKernels: https://github.com/deepseek-ai/TileKernels · DeepSelect: https://github.com/deepseek-ai/DeepSelect
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.4.1 và 3.2.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (27/81): [Flash attention](flash-attention.md)

⬅️ Bài trước: [Phần cứng GPU](phan-cung-gpu.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
