# mHC (Manifold-Constrained Hyper-Connections) và Single-Pass mHC

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 55/81** · Chặng 9: mHC: nhiều luồng residual · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Sinkhorn](sinkhorn.md) · Bài tiếp: [Muon](muon.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Thay vì một "dòng chảy" residual duy nhất, mô hình giữ **4 dòng song song** và học cách trộn chúng ở mỗi lớp. Ma trận trộn bị ép thành "ngẫu nhiên kép" bằng thuật toán [Sinkhorn](sinkhorn.md) để tín hiệu không nổ hoặc tắt qua nhiều lớp. V4.1 cải tiến thành **Single-Pass mHC** để giảm một nửa lưu lượng bộ nhớ.

**Cần biết trước:** [Residual](residual.md) · [Ma trận](ma-tran.md) · [Sinkhorn](sinkhorn.md) · [RMSNorm](rmsnorm.md)
**Liên quan:** [Kernel GPU](kernel-gpu.md) · [Transformer](transformer.md)

---

## 1. Từ residual tới Hyper-Connections

**Residual thường:** $x_{l+1} = x_l + F_l(x_l)$. Một "băng chuyền" duy nhất, mỗi lớp cộng thêm vào.

**Hyper-Connections (HC, ByteDance 2024):** giữ $n$ bản sao $X_l \in \mathbb{R}^{n \times d}$ (V4.1: $n = 4$, $d = 5120$) và học ba bộ hệ số:

$$X_{l+1} = B_l X_l + C_l\, F_l(A_l X_l)$$

| Hệ số | Kích thước | Vai trò | Trong code |
|---|---|---|---|
| $A_l$ | $1 \times n$ | Trộn 4 dòng thành **1 đầu vào** cho lớp | `pre` |
| $C_l$ | $n \times 1$ | Rải **đầu ra** của lớp vào 4 dòng | `post` |
| $B_l$ | $n \times n$ | Trộn 4 dòng với nhau (phần "residual") | `comb` |

Hệ số được **dự đoán theo từng token** từ chính $X_l$ (tạo động): $(A_l, B_l, C_l) = \mathcal{H}(X_l)$.

## 2. Vấn đề của HC và giải pháp "manifold" (mHC)

Qua 40 lớp, tín hiệu residual bị nhân với $B_{40} B_{39} \cdots B_1$. Nếu mỗi $B$ "phóng to" một chút, tích sẽ **nổ**; nếu "thu nhỏ", tích **tắt**. HC gốc không ràng buộc nên huấn luyện quy mô lớn mất ổn định.

**mHC** (DeepSeek, 2025) ép $B_l$ thuộc tập **ma trận ngẫu nhiên kép** (mọi phần tử ≥ 0, mỗi hàng và mỗi cột cộng lại bằng 1):

- Tích của các ma trận ngẫu nhiên kép vẫn là ngẫu nhiên kép, nên **không nổ, không tắt**.
- Trực giác: mỗi dòng nhận một hỗn hợp có tổng trọng số 1, và mỗi dòng cũ "cho đi" tổng cộng 1; "năng lượng" được bảo toàn.

Cách ép: lấy ma trận bất kỳ, chạy [Sinkhorn-Knopp](sinkhorn.md) 20 vòng (chuẩn hoá hàng, rồi cột, rồi hàng…).

Ngoài ra $A_l = \sigma(\cdot) + \epsilon$ (dương) và $C_l = 2\sigma(\cdot)$ (trong khoảng 0 đến 2).

## 3. Single-Pass mHC (mới ở V4.1)

### Nút thắt: lưu lượng bộ nhớ

Với mHC gốc, mỗi lớp phải làm theo thứ tự:

1. Cập nhật residual: $X_l = B_{l-1} X_{l-1} + C_{l-1} Y_{l-1}$
2. Tính hệ số: $(A_l, B_l, C_l) = \mathcal{H}(X_l)$ (cần **đọc hết** $X_l$ để tính chuẩn RMS)
3. Trộn đầu vào: $\hat X_l = A_l X_l$ (phải **chờ** bước 2 xong)

Bước 3 phải đọc $X_l$ (4 × 5120 số) **lần nữa**. Mức lý tưởng là $(2n+2)d$ lượt đọc/ghi; V4 tốn $(4n+4)d$, gấp đôi.

### Giải pháp: dùng hệ số của lớp trước

Công thức (6) của bài báo:

$$X_{l+1} = B_l X_l + C_l\, F_l(\mathbf{A_{l-1}} X_l), \qquad (A_l, B_l, C_l) = \mathcal{H}(X_l)$$

Đầu vào của lớp $l$ trộn bằng $A_{l-1}$ (đã có sẵn), nên khi đọc **từng mảnh** của $X_l$ có thể vừa trộn đầu vào vừa tích luỹ để tính hệ số mới **trong cùng một lượt đọc**. Kernel hợp nhất **Mega-mHC** đạt mức lý tưởng $(2n+2)d$, giảm một nửa so với V4. Theo bài báo, việc lùi một lớp này gần như không làm giảm chất lượng.

```mermaid
flowchart LR
    X[X_l] --> M[trộn bằng A_l-1] --> F[F_l: attention/FFN]
    X --> H[H: tính A_l, B_l, C_l]
    H -->|A_l| N[dùng cho lớp kế tiếp]
    F --> U[X_l+1 = B_l X_l + C_l F]
    H -->|B_l, C_l| U
```

## 4. Ví dụ số (n = 2, d = 1)

```
X = [[1.0], [3.0]]        A_prev = [0.5, 0.5]   →  đầu vào lớp = 0.5·1 + 0.5·3 = 2.0
F(2.0) = 0.4              C = [[1.2], [0.8]]
B = [[0.7, 0.3],          (mỗi hàng và cột cộng = 1)
     [0.3, 0.7]]
X_mới = B·X + C·F = [[0.7+0.9], [0.3+2.1]] + [[0.48], [0.32]] = [[2.08], [2.72]]
```

Tổng các dòng trước là 4,0; sau phần $B$ vẫn là 4,0 (bảo toàn); phần $C \cdot F$ cộng thêm 0,8.

## 5. Trong code

- **Hệ số:** [`Block.hc_mixes`](../DeepSeek-V4.1-Flash/inference/model.py#L950) chuẩn hoá RMS trên toàn bộ 4 × 5120 rồi chiếu ra $(2+n) \times n = 24$ số; [`hc_split_sinkhorn_kernel`](../DeepSeek-V4.1-Flash/inference/kernel.py#L407) tách thành `pre` (4), `post` (4), `comb` (4×4) và chạy Sinkhorn.
- **Trộn:** [`hc_pre`](../DeepSeek-V4.1-Flash/inference/model.py#L959) tính $A X$; [`hc_post`](../DeepSeek-V4.1-Flash/inference/model.py#L964) tính $C \cdot F + B X$.
- **Single-Pass** thể hiện ở [`Block.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L970):
  ```python
  attn_pre, attn_post, attn_comb = self.hc_mixes(x, ...)   # tính từ X hiện tại
  x = self.hc_pre(x, pre_mix)          # nhưng trộn bằng pre_mix của khối TRƯỚC (A_l-1)
  ...
  ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, ...)
  x = self.hc_pre(x, attn_pre)         # FFN dùng hệ số do attention tạo
  return x, ffn_pre                    # đưa A cho lớp sau
  ```
  Mỗi lớp có **hai** khối con (attention, FFN), nên "khối trước" của FFN là attention cùng lớp.
- **Mở/gộp 4 dòng:** [`Transformer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L1261) nhân bản embedding thành 4 (`repeat`), khởi tạo `pre_mix = [1, 0, 0, 0]` ([`make_identity_pre_mix`](../DeepSeek-V4.1-Flash/inference/model.py#L1162)); cuối cùng `hc_pre` gộp lại trước đầu ra.

## Xem thêm

- [Sinkhorn](sinkhorn.md) · [Residual](residual.md) · [Kernel GPU](kernel-gpu.md)

## Nguồn

- Zhu và cộng sự (2024), *Hyper-Connections*: https://arxiv.org/abs/2409.19606
- Xie và cộng sự (2025), *mHC: Manifold-Constrained Hyper-Connections*: https://arxiv.org/abs/2512.24880
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.4.1 (công thức 2–6).

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (56/81): [Muon](muon.md)

⬅️ Bài trước: [Sinkhorn](sinkhorn.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
