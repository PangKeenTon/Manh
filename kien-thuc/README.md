# Kho kiến thức: hiểu DeepSeek-V4.1 từ con số 0

Mỗi thuật ngữ có **một trang riêng**, và các trang **liên kết** với nhau. Gặp từ nào chưa hiểu, bấm vào là đến trang giải thích từ đó. Mỗi trang có cùng cấu trúc:

- **Tóm tắt một câu** ở đầu
- **Cần biết trước**: các trang nền nên đọc trước
- Giải thích chi tiết: công thức, **ví dụ bằng số**, bảng, sơ đồ
- **Trong DeepSeek-V4.1**: liên kết tới **dòng code cụ thể**
- **Xem thêm** và **Nguồn** (bài báo gốc)

👉 Muốn xem bức tranh lớn trước: **[DeepSeek-V4.1 tổng quan](deepseek-v41.md)**

🗺️ Muốn một lộ trình đầy đủ qua cả ba bài báo (V3.2, Engram, V4.1), có lịch học và câu hỏi tự kiểm tra: **[LO_TRINH_DOC.md](../LO_TRINH_DOC.md)**

---

## Lộ trình đọc gợi ý (cho người chưa biết gì)

```mermaid
flowchart TD
    A[1. Toán nền] --> B[2. Mạng nơ-ron và huấn luyện]
    B --> C[3. Mô hình ngôn ngữ]
    C --> D[4. Transformer]
    D --> E[5. Chạy mô hình và phần cứng]
    E --> F[6. Attention hiệu quả: cốt lõi V4.1]
    D --> G[7. Các khối kiến trúc khác]
    C --> H[8. Huấn luyện LLM hiện đại]
    F --> I[9. Tổng hợp: DeepSeek-V4.1]
    G --> I
    H --> I
```

Nếu chỉ có một buổi: đọc **in đậm** trong mỗi nhóm.

### 1. Toán nền
| Trang | Một câu |
|---|---|
| **[Vector](vector.md)** | Danh sách số; tích vô hướng đo độ "giống nhau" |
| **[Ma trận](ma-tran.md)** | Bảng số; nhân ma trận = biến đổi vector |
| [Softmax](softmax.md) | Biến điểm số thành xác suất |
| [Hàm kích hoạt](ham-kich-hoat.md) | ReLU, SiLU, sigmoid: tạo tính phi tuyến |

### 2. Mạng nơ-ron và huấn luyện
| Trang | Một câu |
|---|---|
| **[Mạng nơ-ron](mang-no-ron.md)** | Chồng các phép nhân ma trận + hàm kích hoạt |
| [Tham số](tham-so.md) | Các con số được học; "tổng" và "kích hoạt" |
| **[Hàm mất mát](ham-mat-mat.md)** | Đo mô hình sai bao nhiêu (cross-entropy) |
| **[Gradient descent](gradient-descent.md)** | Đi xuống dốc để giảm sai |
| [Optimizer](optimizer.md) | SGD, Adam, AdamW, cập nhật Sinkhorn |
| [Muon](muon.md) | Optimizer trực giao hoá cập nhật ma trận |
| [Sinkhorn](sinkhorn.md) | Chuẩn hoá luân phiên hàng/cột |

### 3. Mô hình ngôn ngữ
| Trang | Một câu |
|---|---|
| **[Token](token.md)** | Đơn vị văn bản mô hình đọc |
| **[Embedding](embedding.md)** | Mỗi token thành một vector |
| **[Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md)** | Đoán token tiếp theo |
| [Lấy mẫu](lay-mau.md) | Chọn token từ xác suất: nhiệt độ, top-p |

### 4. Transformer
| Trang | Một câu |
|---|---|
| **[Transformer](transformer.md)** | Kiến trúc chồng lớp attention + FFN |
| **[Attention](attention.md)** | Mỗi token "hỏi" các token khác bằng Q, K, V |
| [Residual](residual.md) | Đường tắt cộng đầu vào vào đầu ra |
| [RMSNorm](rmsnorm.md) | Giữ độ lớn vector ổn định |
| [FFN và SwiGLU](ffn-swiglu.md) | Khối "suy nghĩ" theo từng token |
| [RoPE](rope.md) | Mã hoá vị trí bằng phép xoay; YaRN |
| [MHA/GQA/MQA/MLA](mha-gqa-mla.md) | Các cách chia sẻ K, V giữa các head |
| [Attention sink](attention-sink.md) | "Chỗ đổ" trọng số attention thừa |

### 5. Chạy mô hình và phần cứng
| Trang | Một câu |
|---|---|
| **[KV cache](kv-cache.md)** | Lưu K, V để khỏi tính lại; cách tính 890 byte/token |
| **[Prefill và decode](prefill-decode.md)** | Đọc prompt và viết từng token |
| [Prefix caching](prefix-caching.md) | Dùng lại KV của phần prompt trùng |
| [Phần cứng GPU](phan-cung-gpu.md) | HBM, băng thông, tính toán |
| [Kernel GPU](kernel-gpu.md) | Chương trình chạy trên GPU; hợp nhất kernel |
| [FlashAttention](flash-attention.md) | Tính attention theo khối, không lưu ma trận lớn |
| [Lượng tử hoá](luong-tu-hoa.md) | FP8, FP4, MXFP4, NVFP4 |
| [QAT](qat.md) | Huấn luyện có tính tới lượng tử hoá |
| [Song song hoá](song-song-hoa.md) | Chia mô hình ra nhiều GPU |
| [Speculative decoding](speculative-decoding.md) | Đoán nháp rồi kiểm tra |

### 6. Attention hiệu quả: cốt lõi của V4.1
| Trang | Một câu |
|---|---|
| [Sliding window](sliding-window-attention.md) | Chỉ nhìn 128 token gần nhất |
| **[Sparse attention](sparse-attention.md)** | Chỉ nhìn top-k vị trí quan trọng |
| [Indexer](indexer.md) | Bộ chấm điểm rẻ để chọn top-k |
| [Nén KV](nen-kv.md) | Gộp m token thành một mục KV |
| **[CSA2](csa2.md)** | Full / Reindex / Reuse: chia sẻ KV giữa các lớp |
| [Chia sẻ KV giữa các lớp](chia-se-kv-giua-lop.md) | CLA, YOCO, IndexCache… |
| [Indexer phân cấp](hierarchical-sparse-indexer.md) | 16.384 ứng viên cho tầng sâu |
| **[CED](ced.md)** | Encoder tạo KV cho decoder; prefill bằng nửa mô hình |
| [SWA Bounded Replay](swa-bounded-replay.md) | Tái tạo SWA KV gần đúng từ 128 token |

### 7. Các khối kiến trúc khác
| Trang | Một câu |
|---|---|
| **[MoE](moe.md)** | 384 chuyên gia, mỗi token dùng 6 + 1 |
| [Cân bằng tải](can-bang-tai.md) | Bias điều chỉnh, không cần loss phụ |
| [mHC](mhc.md) | 4 dòng residual + Sinkhorn; Single-Pass |
| [Engram](engram.md) | Bộ nhớ tra n-gram 196B tham số |
| [Hàm băm](ham-bam.md) | Biến cụm token thành chỉ số bảng |
| [DSpark](dspark.md) | Bộ nháp 5 token có đầu tự tin |
| [Vision Transformer](vision-transformer.md) | Biến ảnh thành token |

### 8. Huấn luyện LLM hiện đại
| Trang | Một câu |
|---|---|
| **[Tiền huấn luyện](tien-huan-luyen.md)** | 45T token, đoán token tiếp theo |
| [SFT](sft.md) | Học từ hội thoại mẫu; mẫu hội thoại |
| **[Học tăng cường](hoc-tang-cuong.md)** | GRPO, RL bất đồng bộ, nhiệm vụ tổng hợp |
| [Chưng cất](chung-cat.md) | OPD với 40+ mô hình thầy |
| [Reasoning effort](reasoning-effort.md) | Núm vặn mức suy nghĩ 1–100 |
| [Agent](agent.md) | Vòng lặp suy nghĩ ↔ công cụ; đa agent |
| [Đánh giá](danh-gia.md) | Đọc hiểu bảng benchmark |

### 9. Tổng hợp
| Trang | Một câu |
|---|---|
| **[DeepSeek-V4.1 tổng quan](deepseek-v41.md)** | Trang trung tâm |
| [Lịch sử DeepSeek](lich-su-deepseek.md) | Từ DeepSeek LLM tới V4.1 |

---

## Tài liệu khác trong repo

- [GIAI_THICH_DeepSeek_V4.1_Flash.md](../GIAI_THICH_DeepSeek_V4.1_Flash.md): bài giải thích liền mạch, kèm bảng đối chiếu **công thức ↔ dòng code**.
- [DeepSeek-V4.1-Flash/](../DeepSeek-V4.1-Flash/): bài báo PDF và code gốc đã tải về.
