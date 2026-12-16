# Engram (bộ nhớ có điều kiện)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 69/81** · Chặng 10: Engram: bộ nhớ tra bảng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Offload và prefetch](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/offload-prefetch.md) · Bài tiếp: [DSpark](dspark.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Engram là một "cuốn từ điển khổng lồ" (196B tham số) tra bằng **cụm vài token gần nhất** (n-gram): băm cụm đó ra một số thứ tự, lấy vector ở dòng tương ứng, rồi một cổng quyết định có cộng vector đó vào mô hình hay không. Việc **nhớ** được tách khỏi việc **tính toán**.

**Cần biết trước:** [Embedding](embedding.md) · [Hàm băm](ham-bam.md) · [Token](token.md) · [mHC](mhc.md)
**Liên quan:** [MoE](moe.md) · [Optimizer](optimizer.md) · [Sinkhorn](sinkhorn.md)

---

## 1. Động cơ

Rất nhiều kiến thức là **tra cứu tĩnh**: "Hồ Chí" thì tiếp theo thường là "Minh", "New York" là một địa danh… Bắt mạng nơ-ron dùng nhiều lớp tính toán để "nhớ lại" những điều này là phí. Engram cho mô hình một **bảng tra** trực tiếp; các lớp attention/MoE có thể dành sức cho suy luận.

Gọi là "có điều kiện" (conditional) vì việc tra phụ thuộc vào ngữ cảnh gần (n-gram), và kết quả chỉ được dùng nếu cổng đồng ý.

## 2. Quy trình cho mỗi vị trí

```mermaid
flowchart LR
    T[token hiện tại + 3 token trước] --> C[Nén token: The/the/THE → cùng mã]
    C --> H[Băm 2-gram, 3-gram, 4-gram<br/>mỗi loại 8 head]
    H --> L[Tra 24 dòng trong bảng<br/>mỗi dòng 256 chiều]
    L --> P[Chiếu ra key ×4 và value]
    P --> G[Cổng: so key với dòng residual]
    G --> O[Cộng gate × value vào 4 dòng mHC]
```

### Bước 1: nén từ vựng

Các token chỉ khác chữ hoa/thường, dấu, khoảng trắng được gộp: 129.280 token còn **99.092** mã. Nhờ vậy " The", "the", "THE" băm ra cùng kết quả.

### Bước 2: băm đa head

Với mỗi n ∈ {2, 3, 4} và mỗi head h ∈ {1..8}:

$$\text{idx}_{n,h} = \Big(\bigoplus_{k=0}^{n-1} t_{i-k} \cdot m_k\Big) \bmod p_{n,h}$$

- $t_{i-k}$: mã (đã nén) của token cách $k$ vị trí; $m_k$: hệ số nhân lẻ ngẫu nhiên; ⊕ là phép XOR.
- $p_{n,h}$: một **số nguyên tố** khác nhau cho mỗi cặp (n, head), khoảng 16 triệu.
- **8 head** với 8 bảng con khác nhau: hai n-gram có thể **đụng** nhau ở một head, nhưng khó đụng ở cả 8 (xem [Hàm băm](ham-bam.md)).

Tổng 3 × 8 = **24** chỉ số mỗi vị trí, mỗi chỉ số lấy một vector 256 chiều. Ghép lại được 24 × 256 = 6144 chiều.

### Bước 3: cổng phụ thuộc ngữ cảnh

Vector ghép được chiếu (`wkv`) thành **4 key** (mỗi dòng mHC một key) và **1 value**. Với mỗi dòng $j$:

$$g_j = \sigma\!\Big(\text{signed\_sqrt}\big(\tfrac{\langle \hat h_j \odot w,\ \hat k_j \rangle}{\sqrt d}\big)\Big), \qquad h_j \leftarrow h_j + g_j \cdot v$$

($\hat{\ }$ là chuẩn hoá RMS.) Nếu thông tin tra được **khớp** với ngữ cảnh hiện tại ($h$ và $k$ cùng hướng), cổng mở; nếu là va chạm băm vô nghĩa, cổng đóng.

## 3. Kích thước

| | Giá trị |
|---|---|
| Số module | 2, ở **lớp 1 và lớp 14** |
| Số dòng mỗi module | ~384 triệu (= 3 loại n-gram × 8 head × ~16M) |
| Mỗi dòng | 256 chiều, FP8 |
| Tham số | ~98B mỗi module, tổng **196B** |
| Tham số dùng mỗi token | 24 dòng × 256 = rất nhỏ |

## 4. Vì sao rẻ khi chạy

- Chỉ số băm chỉ phụ thuộc **token đầu vào**, biết **trước khi** chạy mô hình. Có thể **tải trước** (prefetch) các dòng cần thiết từ RAM CPU qua RDMA trong khi GPU đang chạy lớp 0.
- Bảng không cần nằm trên GPU khi phục vụ (khi RL rollout thì để trên GPU).

## 5. So với Engram gốc

V4.1 giữ: nén tokenizer, băm đa head, cổng theo ngữ cảnh, tích hợp đa nhánh (mỗi dòng mHC một key). Bỏ: **tích chập nhân quả ngắn** (lợi ích không đáng so với độ phức tạp). Thêm: tối ưu bảng bằng **cập nhật cân bằng Sinkhorn** thay cho Adam (tiết kiệm bộ nhớ trạng thái optimizer; xem [Optimizer](optimizer.md)). Learning rate của Engram nhân 5.

## 6. Trong code

- Nén từ vựng: [`build_compressed_token_map`](../DeepSeek-V4.1-Flash/inference/engram.py#L17)
- Số nguyên tố riêng biệt: [`find_next_prime`](../DeepSeek-V4.1-Flash/inference/engram.py#L9), dùng trong `EngramLayout.from_args`
- Băm: [`NgramHashState.forward`](../DeepSeek-V4.1-Flash/inference/engram.py#L160)
  ```python
  products = tokens.unsqueeze(2) * self.multipliers
  rolling = products[..., 0]
  for i in range(1, max_ngram_size):
      rolling = torch.bitwise_xor(rolling, products[..., i])   # sau bước i: băm của (i+1)-gram
      hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
  ```
  Lưu ý: n-gram không vượt qua đầu chuỗi hay vùng ảnh (đánh dấu `DEAD`); chỗ trống điền `pad_id`.
- Bảng FP8: [`ParallelEngramEmbedding`](../DeepSeek-V4.1-Flash/inference/model.py#L296), chia theo dòng cho các GPU.
- Cổng và cộng vào residual: [`Engram.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L350).
- Gọi **trước** khối của lớp 1 và lớp 14: [`Transformer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L1265).

## Xem thêm

- [Hàm băm](ham-bam.md) · [Embedding](embedding.md) · [MoE](moe.md) (hai kiểu "thưa": MoE thưa về tính toán, Engram thưa về tra cứu)

## Nguồn

- Cheng và cộng sự (2026), *Engram: Conditional Memory via Scalable Lookup*, arXiv:2601.07372.
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.4.2, 2.5 và 3.1.3.

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 10: Engram: bộ nhớ tra bảng**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-10--engram-bộ-nhớ-tra-bảng).

### ➡️ Bài tiếp theo (70/81): [DSpark](dspark.md)

⬅️ Bài trước: [Offload và prefetch](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/offload-prefetch.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
