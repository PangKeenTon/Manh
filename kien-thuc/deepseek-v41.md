# DeepSeek-V4.1-Flash: trang tổng quan

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 79/81** · Chặng 13: Tổng hợp DeepSeek-V4.1 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Đánh giá](danh-gia.md) · Bài tiếp: [Bài giải thích V4.1](../GIAI_THICH_DeepSeek_V4.1_Flash.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Mô hình MoE đa phương thức gồm 552B tham số thân + 196B Engram, mỗi token chỉ dùng 8B (khi đọc) hoặc 16B (khi viết), ngữ cảnh 1 triệu token, và chỉ tốn **890 byte KV cache cho mỗi token**, được thiết kế để làm agent rẻ và nhanh.

Đây là **trang trung tâm**: mỗi mục dưới đây trỏ tới trang giải thích chi tiết.

---

## 1. Bức tranh một trang

```mermaid
flowchart BT
    IN[Văn bản + ảnh] --> EMB[Embedding token<br/>+ ViT cho ảnh]
    EMB --> HC[Mở 4 dòng residual mHC]
    HC --> ENC[ENCODER: lớp 0–19<br/>lớp 0–1: chỉ SWA<br/>lớp 2,8,14: CSA2 Full, nén 2:1<br/>còn lại: Reuse<br/>Engram ở lớp 1 và 14]
    ENC -->|H ở giữa → KV toàn cục| DEC[DECODER: lớp 20–39<br/>lớp 20: Full, không nén<br/>24,28,32,36: Reindex<br/>còn lại: Reuse]
    DEC --> OUT[Gộp 4 dòng → logit → token]
    DEC -.lớp 37-39.-> DS[DSpark: nháp 5 token]
```

Mỗi lớp = [attention](attention.md) (CSA2 + [SWA](sliding-window-attention.md)) + [MoE](moe.md), nối bằng [mHC](mhc.md).

## 2. Thông số chính

| Mục | Giá trị | Giải thích |
|---|---|---|
| Số lớp | 40 (20 encoder + 20 decoder) | [CED](ced.md) |
| Chiều ẩn | 5120 | [Embedding](embedding.md) |
| Attention | 64 head × 512, Query nén 1280 | [MHA/GQA/MLA](mha-gqa-mla.md) |
| Cửa sổ | 128 token | [Sliding window](sliding-window-attention.md) |
| Top-k | 512 mục KV | [Sparse attention](sparse-attention.md) |
| Indexer | 32 head × 128, FP4 | [Indexer](indexer.md) |
| Ứng viên | 2048 khối × 8 = 16.384 | [Indexer phân cấp](hierarchical-sparse-indexer.md) |
| MoE | 1 chung + 384 định tuyến, chọn 6, trung gian 2304 | [MoE](moe.md) |
| mHC | 4 dòng, Sinkhorn 20 vòng | [mHC](mhc.md) · [Sinkhorn](sinkhorn.md) |
| Engram | 2 module (lớp 1, 14), n-gram 2–4, 8 head | [Engram](engram.md) |
| DSpark | 3 khối, nháp 5 token | [DSpark](dspark.md) |
| KV chính | FP4 (E2M1, scale E4M3 mỗi 16) | [Lượng tử hoá](luong-tu-hoa.md) · [QAT](qat.md) |
| Dữ liệu | 45T token, ngữ cảnh 64K → 1M | [Tiền huấn luyện](tien-huan-luyen.md) |

## 3. Các ý tưởng mới, theo câu hỏi "giải quyết vấn đề gì?"

| Vấn đề | Ý tưởng | Trang |
|---|---|---|
| KV cache quá lớn | Nén chuỗi, chia sẻ giữa lớp, FP4 | [CSA2](csa2.md) · [Nén KV](nen-kv.md) · [Chia sẻ KV](chia-se-kv-giua-lop.md) |
| Prefill tốn kém | Chỉ chạy encoder trên prompt | [CED](ced.md) |
| Thiếu SWA KV khi cache hit | Chạy lại 128 token gần đúng | [SWA Bounded Replay](swa-bounded-replay.md) |
| Indexer tầng sâu tốn theo độ dài | Danh sách ứng viên cố định | [Indexer phân cấp](hierarchical-sparse-indexer.md) |
| mHC tốn băng thông bộ nhớ | Dùng hệ số của lớp trước | [mHC](mhc.md) |
| Nhớ sự kiện tốn tính toán | Bảng tra n-gram | [Engram](engram.md) · [Hàm băm](ham-bam.md) |
| Decode chậm | Bộ nháp + lập lịch theo độ tự tin | [DSpark](dspark.md) · [Speculative decoding](speculative-decoding.md) |
| Chi phí token đầu ra | Điều khiển mức suy nghĩ | [Reasoning effort](reasoning-effort.md) |
| Optimizer tốn bộ nhớ cho bảng lớn | Cập nhật cân bằng Sinkhorn | [Optimizer](optimizer.md) · [Muon](muon.md) |

## 4. Huấn luyện

[Tiền huấn luyện](tien-huan-luyen.md) → [SFT](sft.md) → [Học tăng cường](hoc-tang-cuong.md) (nhiệm vụ tổng hợp, RL bất đồng bộ) → [Chưng cất OPD](chung-cat.md) (40+ thầy). Kết quả: xem [Đánh giá](danh-gia.md).

## 5. Đọc code ở đâu

| File | Nội dung | Trang liên quan |
|---|---|---|
| [`inference/model.py`](../DeepSeek-V4.1-Flash/inference/model.py) | Toàn bộ mô hình | gần như tất cả |
| [`inference/kernel.py`](../DeepSeek-V4.1-Flash/inference/kernel.py) | Kernel GPU: lượng tử hoá, sparse attention, Sinkhorn | [Kernel GPU](kernel-gpu.md) |
| [`inference/engram.py`](../DeepSeek-V4.1-Flash/inference/engram.py) | Băm n-gram | [Engram](engram.md) |
| [`inference/vision.py`](../DeepSeek-V4.1-Flash/inference/vision.py) | ViT + Aligner | [ViT](vision-transformer.md) |
| [`inference/generate.py`](../DeepSeek-V4.1-Flash/inference/generate.py) | Vòng lặp sinh | [Prefill/decode](prefill-decode.md) · [Lấy mẫu](lay-mau.md) |
| [`encoding/encoding.py`](../DeepSeek-V4.1-Flash/encoding/encoding.py) | Định dạng hội thoại, công cụ | [SFT](sft.md) · [Agent](agent.md) |

Bảng đối chiếu công thức ↔ dòng code đầy đủ: [GIAI_THICH_DeepSeek_V4.1_Flash.md](../GIAI_THICH_DeepSeek_V4.1_Flash.md).

## 6. Hạn chế (theo chính bài báo và quan sát)

- Kiến thức hiếm (SimpleQA) và ngữ cảnh dài (LongBench) vẫn kém V4-Pro.
- Còn khoảng cách với các mô hình đóng hàng đầu ở một số bài (HLE, Terminal-Bench 3.0/4.0, agent thị giác).
- Code công khai là bản **tham khảo**: chạy cả 40 lớp khi prefill, không có Bounded Replay, không dùng DSpark trong `generate.py`.

## Xem thêm

- [Mục lục kiến thức](README.md) · [Lịch sử DeepSeek](lich-su-deepseek.md)

## Nguồn

- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash* (PDF trong [thư mục tải về](../DeepSeek-V4.1-Flash/)).

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (80/81): [Bài giải thích V4.1](../GIAI_THICH_DeepSeek_V4.1_Flash.md)

⬅️ Bài trước: [Đánh giá](danh-gia.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
