# Transformer

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 14/81** · Chặng 4: Transformer · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Lấy mẫu](lay-mau.md) · Bài tiếp: [Attention](attention.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Transformer là kiến trúc mạng nơ-ron gồm nhiều lớp giống nhau xếp chồng; mỗi lớp có một khối Attention (trộn thông tin giữa các token) và một khối FFN (xử lý riêng từng token), nối với nhau bằng đường residual.

**Cần biết trước:** [Mạng nơ-ron](mang-no-ron.md) · [Embedding](embedding.md)
**Các thành phần:** [Attention](attention.md) · [FFN và SwiGLU](ffn-swiglu.md) · [Residual](residual.md) · [RMSNorm](rmsnorm.md) · [RoPE](rope.md)

---

## 1. Bức tranh toàn cảnh

```mermaid
flowchart BT
    A[Token ids] --> B[Embedding]
    B --> L1[Lớp 1: Attention + FFN]
    L1 --> L2[Lớp 2: Attention + FFN]
    L2 --> D[...]
    D --> LN[Lớp N]
    LN --> N[Norm cuối]
    N --> H[Head: logits 129.280 token]
    H --> S[Softmax → xác suất token tiếp theo]
```

## 2. Một lớp (block)

Dạng "pre-norm" phổ biến hiện nay:

```
x = x + Attention(Norm(x))     ← token nhìn nhau
x = x + FFN(Norm(x))           ← mỗi token tự "suy nghĩ"
```

| Thành phần | Vai trò | Trang |
|---|---|---|
| Attention | Lấy thông tin từ các token khác | [Attention](attention.md) |
| FFN | Biến đổi từng token, nơi chứa nhiều "kiến thức" | [FFN và SwiGLU](ffn-swiglu.md), [MoE](moe.md) |
| Residual (`x + ...`) | Giữ thông tin cũ, giúp huấn luyện mạng sâu | [Residual](residual.md) |
| Norm | Giữ độ lớn vector ổn định | [RMSNorm](rmsnorm.md) |
| Mã hoá vị trí | Cho biết token ở đâu | [RoPE](rope.md) |

## 3. Vì sao Transformer thắng

Trước 2017, mô hình ngôn ngữ chủ yếu là **RNN/LSTM**: đọc từng token một theo thứ tự, nên chậm và hay "quên" thông tin xa. Transformer cho mọi token nhìn mọi token khác **cùng lúc**, nên:

- Huấn luyện song song cực tốt trên GPU.
- Nối được thông tin ở rất xa mà không bị pha loãng.

Cái giá: attention đầy đủ tốn chi phí **bình phương** theo độ dài chuỗi, và cần lưu [KV cache](kv-cache.md) lớn dần. Phần lớn sáng kiến của DeepSeek-V4.1 nhằm giảm đúng cái giá này.

## 4. Encoder, decoder và "decoder-only"

Transformer gốc (2017) có hai nửa: **encoder** (đọc câu nguồn, nhìn hai chiều) và **decoder** (sinh câu đích, chỉ nhìn về trước). GPT, Claude, DeepSeek… đều là **decoder-only**: chỉ có một chồng lớp nhân quả.

⚠️ Chữ "encoder/decoder" trong [CED](ced.md) của DeepSeek-V4.1 mang **nghĩa khác**: cả hai nửa đều nhân quả (chỉ nhìn về trước); "encoder" chỉ là 20 lớp dưới, nơi tạo KV cache dùng chung cho 20 lớp trên ("decoder"). Toàn bộ vẫn là một mô hình sinh văn bản kiểu decoder-only.

## 5. Transformer của DeepSeek-V4.1 khác bản gốc thế nào

| Bản gốc 2017 | DeepSeek-V4.1 | Trang |
|---|---|---|
| Attention đầy đủ, nhiều head | Cửa sổ trượt + attention thưa trên KV nén, dùng chung giữa các lớp | [CSA2](csa2.md) |
| FFN dày | MoE: 384 expert + 1 dùng chung | [MoE](moe.md) |
| 1 luồng residual | 4 luồng (mHC) | [mHC](mhc.md) |
| LayerNorm | RMSNorm | [RMSNorm](rmsnorm.md) |
| Mã hoá vị trí sin/cos cộng vào | RoPE + YaRN | [RoPE](rope.md) |
| ReLU | SwiGLU có kẹp | [FFN và SwiGLU](ffn-swiglu.md) |
| — | Bảng tra n-gram (Engram) ở lớp 1 và 14 | [Engram](engram.md) |
| — | Đầu nháp DSpark cho speculative decoding | [DSpark](dspark.md) |

Code: lớp [`Block`](../DeepSeek-V4.1-Flash/inference/model.py#L909) (một lớp) và [`Transformer`](../DeepSeek-V4.1-Flash/inference/model.py#L1186) (cả mô hình).

## Xem thêm

- [DeepSeek-V4.1 tổng quan](deepseek-v41.md)

## Nguồn

- Vaswani và cộng sự (2017), *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- Jay Alammar, *The Illustrated Transformer*: https://jalammar.github.io/illustrated-transformer/
- Karpathy, video "Let's build GPT: from scratch, in code, spelled out": https://www.youtube.com/watch?v=kCc8FmEb1nY
- 3Blue1Brown, *Transformers, the tech behind LLMs*: https://www.3blue1brown.com/lessons/gpt

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (15/81): [Attention](attention.md)

⬅️ Bài trước: [Lấy mẫu](lay-mau.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
