# Phần cứng: GPU, HBM, băng thông, SSD

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 25/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Prefix caching](prefix-caching.md) · Bài tiếp: [Kernel GPU](kernel-gpu.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** GPU tính toán cực nhanh nhưng bộ nhớ của nó nhỏ và việc chuyển dữ liệu thì chậm hơn tính toán nhiều; vì vậy với mô hình lớn, câu hỏi thường không phải "tính được không" mà là "dữ liệu có kịp tới không".

**Cần biết trước:** [KV cache](kv-cache.md) · [Prefill và decode](prefill-decode.md)
**Liên quan:** [Kernel GPU](kernel-gpu.md) · [Lượng tử hoá](luong-tu-hoa.md) · [Song song hoá](song-song-hoa.md)

---

## 1. Các tầng bộ nhớ

| Tầng | Dung lượng (cỡ) | Tốc độ (cỡ) | Ghi chú |
|---|---|---|---|
| Thanh ghi, bộ nhớ chia sẻ (SRAM) trên chip | vài chục MB tổng | rất nhanh | Nơi kernel thực sự tính |
| **HBM** (bộ nhớ GPU) | 80 GB (H100) đến ~192 GB+ | ~3 TB/giây (H100) | Chứa trọng số và KV đang dùng |
| RAM máy chủ (host DRAM) | hàng TB mỗi máy | qua PCIe/RDMA, chậm hơn HBM nhiều lần | |
| SSD / hệ thống file phân tán | hàng trăm TB | chậm hơn nữa | DeepSeek có hệ thống file riêng tên 3FS |

## 2. Bị giới hạn bởi tính toán hay bởi bộ nhớ

**Cường độ số học** (arithmetic intensity) = số phép tính / số byte phải đọc.

- **Prefill:** mỗi trọng số được dùng cho hàng nghìn token cùng lúc, nên cường độ cao: **giới hạn bởi tính toán** (compute-bound).
- **Decode:** mỗi trọng số và mỗi byte KV đọc vào chỉ dùng cho 1 token, nên cường độ thấp: **giới hạn bởi bộ nhớ** (memory-bound).

Vì thế, giảm số byte KV phải đọc ở mỗi bước decode giúp tăng tốc trực tiếp. Đây là lý do [lượng tử hoá](luong-tu-hoa.md) và [attention thưa](sparse-attention.md) quan trọng.

## 3. Ví dụ: đọc một KV cache

Một yêu cầu ngữ cảnh 1 triệu token:

| Mô hình | KV toàn cục | Đọc hết ở 3 TB/giây |
|---|---|---|
| Transformer cổ điển ~1,3 MB/token (ví dụ ở trang [KV cache](kv-cache.md)) | ~1,3 TB | không vừa một GPU |
| DeepSeek-V4.1 890 byte/token | 0,89 GB | ~0,3 mili-giây |

Thực tế V4.1 còn không đọc hết, vì [attention thưa](sparse-attention.md) chỉ đọc top-512 mục cho mỗi query (indexer thì vẫn phải quét các indexer K).

## 4. Ba ràng buộc mà bài báo nhắc tới

1. **Dung lượng HBM:** giới hạn số yêu cầu chạy cùng lúc, tức thông lượng.
2. **Dung lượng SSD và RAM:** giới hạn bao nhiêu KV được giữ lại để dùng lại ([prefix caching](prefix-caching.md)).
3. **Băng thông I/O và mạng:** giới hạn tốc độ nạp và di chuyển KV giữa các máy.

## 5. Định dạng số và phần cứng

GPU đời mới có lõi tính chuyên dụng cho FP8 và FP4: nhân ma trận FP8 nhanh gấp khoảng 2 lần BF16, FP4 gấp khoảng 4 lần. Hình 2 của bài báo đếm FLOPs với trọng số BF16 : FP8 : FP4 = 1 : 0,5 : 0,25 vì lý do này. Với **KV cache**, FP4 chủ yếu để **tiết kiệm dung lượng**, không phải để tính nhanh: KV được giải lượng tử trước khi tính attention.

## Xem thêm

- [Kernel GPU](kernel-gpu.md) · [Lượng tử hoá](luong-tu-hoa.md) · [Song song hoá](song-song-hoa.md) · [Prefix caching](prefix-caching.md)

## Nguồn

- Horace He, *Making Deep Learning Go Brrrr From First Principles*: https://horace.io/brrr_intro.html
- NVIDIA H100 datasheet: https://www.nvidia.com/en-us/data-center/h100/
- DeepSeek 3FS: https://github.com/deepseek-ai/3FS

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (26/81): [Kernel GPU](kernel-gpu.md)

⬅️ Bài trước: [Prefix caching](prefix-caching.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
