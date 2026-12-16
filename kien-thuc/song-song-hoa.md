# Song song hoá: chia mô hình lên nhiều GPU

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 30/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [QAT](qat.md) · Bài tiếp: [Speculative decoding](speculative-decoding.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Một mô hình 552 tỷ tham số không vừa một GPU, và huấn luyện trên 45 nghìn tỷ token không thể làm trên một máy; người ta chia dữ liệu, các lớp, các ma trận, các expert và cả chuỗi token ra hàng nghìn GPU theo nhiều cách cùng lúc.

**Cần biết trước:** [Phần cứng GPU](phan-cung-gpu.md) · [MoE](moe.md)
**Liên quan:** [Kernel GPU](kernel-gpu.md) · [Tiền huấn luyện](tien-huan-luyen.md)

---

## 1. Các kiểu song song

| Kiểu | Chia cái gì | Ví dụ |
|---|---|---|
| **Data parallel (DP)** | Mỗi GPU một phần dữ liệu, có bản sao đầy đủ của mô hình, cộng gradient lại | Cách đơn giản nhất |
| **Tensor parallel (TP)** | Chia một ma trận theo hàng hoặc cột ra nhiều GPU | `ColumnParallelLinear`, `RowParallelLinear` trong code |
| **Pipeline parallel (PP)** | Mỗi GPU giữ một nhóm lớp liên tiếp, dữ liệu chảy qua như dây chuyền | Lớp 0–9 ở GPU 1, lớp 10–19 ở GPU 2… |
| **Expert parallel (EP)** | Mỗi GPU giữ một nhóm expert; token được gửi tới GPU có expert nó cần | Thư viện DeepEP |
| **Context parallel (CP)** | Chia một chuỗi rất dài ra nhiều GPU | Huấn luyện ở 1 triệu token |
| **Engram parallel** (V4.1) | Chia các hàng của bảng Engram ra một nhóm tiến trình | Mục 3.1.3 |

## 2. Trong code mẫu DeepSeek-V4.1

Code chạy với `torchrun --nproc-per-node 8`, tức **8 GPU**, mỗi GPU một "rank":

- `ColumnParallelLinear`: mỗi GPU giữ một phần **cột đầu ra**, ví dụ 64 head attention chia 8, mỗi GPU 8 head.
- `RowParallelLinear`: mỗi GPU giữ một phần **hàng đầu vào**, kết quả cộng lại bằng `dist.all_reduce`.
- `MoE`: 384 expert chia 8, mỗi GPU 48 expert; kết quả cộng bằng `all_reduce`.
- `ParallelEmbedding`: mỗi GPU giữ một phần từ vựng.
- [`convert.py`](../DeepSeek-V4.1-Flash/inference/convert.py) cắt checkpoint thành 8 file, mỗi file cho một GPU.

## 3. Thách thức riêng của V4.1 khi huấn luyện

### Chia sẻ attention qua ranh giới pipeline (mục 3.1.2)

Với [CSA2](csa2.md), lớp 3 cần KV của lớp 2, nhưng hai lớp có thể nằm trên hai GPU khác nhau trong pipeline. DeepSeek dùng:

- **Shadow indexer:** đặt một bản sao nhẹ của indexer ở mỗi giai đoạn cần nó; một "chủ sở hữu" duy nhất lo tối ưu và lưu checkpoint, các bản sao được đồng bộ tham số và gom gradient.
- **Mở rộng gói dữ liệu pipeline:** gửi kèm KV và chỉ số top-k qua kênh truyền giữa các giai đoạn.
- **Quản lý trạng thái chia sẻ theo micro-batch:** giữ các trạng thái dùng chung cho tới khi người dùng cuối cùng xong, rồi giải phóng ngay.

### Đa phương thức (mục 3.1.1)

- **Bộ mã hoá ảnh tách rời:** mỗi bước chia 3 pha, ảnh forward → LLM forward/backward → ảnh backward, để hai phần không cản trở nhau.
- **Chia đều ảnh:** ảnh trong một chuỗi siêu dài được chia đều cho các rank CP, mỗi ảnh chỉ đọc một lần.
- **Chồng giao tiếp lên tính toán** trong huấn luyện tương phản: thu thập đặc trưng ảnh trong lúc tính phần chữ.

## 4. Khi triển khai

**EPD disaggregation:** mã hoá ảnh, prefill, decode chạy trên các cụm riêng (xem [Prefill và decode](prefill-decode.md)). Bảng Engram được chia nhỏ và **tải trước** từ RAM qua RDMA trong lúc GPU đang tính khối đầu tiên.

## Xem thêm

- [Kernel GPU](kernel-gpu.md) · [Phần cứng GPU](phan-cung-gpu.md) · [MoE](moe.md)

## Nguồn

- Shoeybi và cộng sự (2019), *Megatron-LM* (tensor parallel): https://arxiv.org/abs/1909.08053
- Huang và cộng sự (2019), *GPipe* (pipeline parallel): https://arxiv.org/abs/1811.06965
- DeepSeek DualPipe: https://github.com/deepseek-ai/DualPipe · DeepEP: https://github.com/deepseek-ai/DeepEP
- Hugging Face, *The Ultra-Scale Playbook*: https://huggingface.co/spaces/nanotron/ultrascale-playbook
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 3.1.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (31/81): [Speculative decoding](speculative-decoding.md)

⬅️ Bài trước: [QAT](qat.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
