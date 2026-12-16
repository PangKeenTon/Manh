# Vision Transformer (ViT) và cách mô hình "nhìn" ảnh

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 71/81** · Chặng 11: DSpark và thị giác · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [DSpark](dspark.md) · Bài tiếp: [Tiền huấn luyện](tien-huan-luyen.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Ảnh được cắt thành các ô vuông 14×14 pixel; mỗi ô thành một vector và một Transformer (DeepSeek-ViT, 32 lớp) xử lý chúng. Sau đó cứ 3×3 ô được gộp lại và chiếu sang không gian của mô hình ngôn ngữ, để ảnh trở thành một chuỗi "token ảnh" đứng xen giữa văn bản.

**Cần biết trước:** [Transformer](transformer.md) · [Attention](attention.md) · [Embedding](embedding.md) · [RoPE](rope.md)
**Liên quan:** [MoE](moe.md) · [Cân bằng tải](can-bang-tai.md)

---

## 1. Từ ảnh tới token

```mermaid
flowchart LR
    I[Ảnh tới ~1344×1344] --> P[Cắt ô 14×14 pixel]
    P --> E[Chiếu tuyến tính: 3×14×14=588 → 1024]
    E --> V[32 lớp ViT, attention 2 chiều + RoPE 2D]
    V --> U[Gộp 3×3 ô kề nhau: 9×1024 → 9216]
    U --> M[MLP 2 lớp → 5120]
    M --> L[Chèn vào chuỗi token của mô hình ngôn ngữ]
```

### Ví dụ đếm token

Ảnh 1344 × 1344: 96 × 96 = 9216 ô. Gộp 3×3 còn 32 × 32 = 1024 token ảnh. Thêm 1 token "xuống dòng" mỗi hàng và token mở/đóng: $32 \times 33 + 2 = 1058$ token.

## 2. DeepSeek-ViT khác ViT gốc ở đâu

| ViT gốc (2020) | DeepSeek-ViT | Lý do |
|---|---|---|
| Embedding vị trí tuyệt đối, kích thước cố định | **RoPE 2D** | Nhận ảnh **độ phân giải bất kỳ** |
| Tích chập để cắt ô | **Phép chiếu tuyến tính** | Tương thích với optimizer [Muon](muon.md) |
| LayerNorm, GELU | **RMSNorm**, **SwiGLU** | Giống thiết kế LLM |
| Huấn luyện sẵn từ bên ngoài | **Huấn luyện từ đầu** | |

**RoPE 2D:** một nửa chiều của mỗi head xoay theo **hàng**, nửa kia xoay theo **cột** của ô, nên attention biết hai ô cách nhau bao nhiêu theo mỗi hướng.

Attention trong ViT là **hai chiều** (mọi ô nhìn mọi ô), khác với mô hình ngôn ngữ (nhân quả).

## 3. Gộp 3×3 (pixel-unshuffle)

9 vector 1024 chiều của một vùng 3×3 được **xếp nối** thành một vector 9216 chiều (không mất thông tin), rồi MLP chiếu xuống 5120. Số token ảnh giảm 9 lần.

## 4. Huấn luyện

- Trước tiên ViT được huấn luyện **tương phản** (ghép ảnh với mô tả, kiểu CLIP).
- Trong tiền huấn luyện LLM: ViT **đóng băng** đến giai đoạn giảm learning rate (chỉ lớp chuẩn hoá cuối và bộ chiếu được học), sau đó mở ra học cùng với learning rate nhỏ hơn.
- Token ảnh có [bias cân bằng tải riêng](can-bang-tai.md) trong MoE, và không tham gia n-gram của [Engram](engram.md).

## 5. Trong code

- [`ViT`](../DeepSeek-V4.1-Flash/inference/vision.py#L87): `PatchEmbed` (tuyến tính) → 32 `Block` (RMSNorm, attention có RoPE 2D, SwiGLU) → RMSNorm.
- [`Aligner`](../DeepSeek-V4.1-Flash/inference/vision.py#L106): `F.unfold(x, 3, stride=3)` chính là gộp 3×3, rồi `w2(gelu(w1(x)))`.
- [`image_processor.py`](../DeepSeek-V4.1-Flash/inference/image_processor.py#L132): bố cục token ảnh `[START] (IMAGE×w, NEWLINE)×h [END]`.
- [`Transformer.merge_image_embeddings`](../DeepSeek-V4.1-Flash/inference/model.py#L1231): ghi đè embedding ở vị trí token ảnh bằng đầu ra của Aligner.

## Xem thêm

- [Transformer](transformer.md) · [RoPE](rope.md) · [Embedding](embedding.md)

## Nguồn

- Dosovitskiy và cộng sự (2020), *An Image is Worth 16x16 Words*: https://arxiv.org/abs/2010.11929
- Radford và cộng sự (2021), *CLIP*: https://arxiv.org/abs/2103.00020
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.1.1.

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 11: DSpark và thị giác**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra của chặng này](../LO_TRINH_DOC.md#chặng-11--dspark-và-thị-giác).

### ➡️ Bài tiếp theo (72/81): [Tiền huấn luyện](tien-huan-luyen.md)

⬅️ Bài trước: [DSpark](dspark.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
