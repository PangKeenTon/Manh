# FlashAttention và softmax trực tuyến (online softmax)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 27/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Kernel GPU](kernel-gpu.md) · Bài tiếp: [Lượng tử hóa](luong-tu-hoa.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** FlashAttention tính attention theo từng khối nhỏ nằm gọn trong bộ nhớ nhanh của GPU, dùng mẹo "softmax trực tuyến" để không bao giờ phải ghi ra bảng điểm N×N khổng lồ; kết quả y hệt nhưng nhanh hơn và tốn ít bộ nhớ hơn nhiều.

**Cần biết trước:** [Attention](attention.md) · [Softmax](softmax.md) · [Phần cứng GPU](phan-cung-gpu.md)
**Liên quan:** [Kernel GPU](kernel-gpu.md) · [Attention sink](attention-sink.md)

---

## 1. Vấn đề

Cách tính "ngây thơ": tạo ma trận điểm $S = QK^\top$ kích thước N×N, softmax, rồi nhân V. Với N = 100.000, ma trận đó có 10 tỷ số, không vừa bộ nhớ nhanh, phải ghi ra rồi đọc lại từ HBM (chậm).

## 2. Softmax trực tuyến

Ta muốn $o = \sum_j e^{s_j} v_j \,/\, \sum_j e^{s_j}$ nhưng chỉ được xem từng khối $s_j$ một. Giữ ba biến chạy:

- $m$: điểm lớn nhất đã thấy (để trừ đi, tránh tràn số khi lấy mũ);
- $\ell$: tổng $e^{s_j - m}$;
- $o$: tổng có trọng số $e^{s_j - m} v_j$.

Khi gặp khối mới có max lớn hơn ($m_{\text{mới}}$), **nhân lại** các giá trị cũ với $e^{m_{\text{cũ}} - m_{\text{mới}}}$ rồi cộng phần mới. Cuối cùng $o / \ell$ là kết quả chính xác.

## 3. Trong code DeepSeek-V4.1

[`sparse_attn_kernel`](../DeepSeek-V4.1-Flash/inference/kernel.py#L311) là một kernel kiểu FlashAttention, có thêm hai điểm:

1. **Thưa:** mỗi query không duyệt mọi token mà duyệt danh sách `topk_idxs` (128 vị trí gần + tối đa 512 vị trí do indexer chọn), gom các KV tương ứng theo từng khối 64.
2. **Sink:** cộng $e^{\text{sink} - m}$ vào mẫu số ở cuối (xem [Attention sink](attention-sink.md)).

Các dòng tương ứng:

```
scores_scale = exp(scores_max_prev - scores_max)     # hệ số nhân lại khi max thay đổi
acc_s        = exp(acc_s - scores_max)
sum_exp      = sum_exp * scores_scale + sum(acc_s)   # cập nhật ℓ
acc_o       *= scores_scale;  acc_o += acc_s @ kv    # cập nhật o
...
acc_o /= sum_exp                                     # chia cuối cùng
```

Kernel còn dùng giá trị khởi đầu −10³⁰ thay cho −∞, để một hàng không có vị trí hợp lệ nào cho ra 0 thay vì NaN.

Bản dùng trong sản xuất của DeepSeek là thư viện **FlashMLA**, với kernel gộp "RoPE + attention + RoPE + đổi kiểu" (mục 3.2 của bài).

## Xem thêm

- [Kernel GPU](kernel-gpu.md) · [Phần cứng GPU](phan-cung-gpu.md) · [Sparse attention](sparse-attention.md)

## Nguồn

- Dao và cộng sự (2022), *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*: https://arxiv.org/abs/2205.14135
- Milakov & Gimelshein (2018), *Online normalizer calculation for softmax*: https://arxiv.org/abs/1805.02867
- FlashMLA: https://github.com/deepseek-ai/FlashMLA

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (28/81): [Lượng tử hóa](luong-tu-hoa.md)

⬅️ Bài trước: [Kernel GPU](kernel-gpu.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
