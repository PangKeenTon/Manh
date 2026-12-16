# Ma trận, phép nhân ma trận và lớp tuyến tính

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 2/81** · Chặng 1: Toán nền · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Vector](vector.md) · Bài tiếp: [Softmax](softmax.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Ma trận là một bảng số; nhân một vector với ma trận sẽ biến nó thành một vector mới. Đây là phép tính chiếm hơn 90% công sức của mọi mô hình ngôn ngữ.

**Cần biết trước:** [Vector và tích vô hướng](vector.md)
**Trang này là nền cho:** [Tham số](tham-so.md) · [Mạng nơ-ron](mang-no-ron.md) · [Attention](attention.md) · [MLA](mha-gqa-mla.md)

---

## 1. Ma trận là gì

Ma trận là bảng số có **m hàng** và **n cột**, gọi là ma trận kích thước m × n:

```
W = | 1  0  2 |      (2 hàng × 3 cột)
    | 0  1  1 |
```

## 2. Nhân vector với ma trận

Cho vector $x$ có n phần tử và ma trận $W$ kích thước m × n. Kết quả $y = Wx$ là vector có **m** phần tử, trong đó phần tử thứ i bằng **tích vô hướng của hàng i với x**:

$$y_i = \sum_{j=1}^{n} W_{ij}\, x_j$$

### Ví dụ có số

```
x = [3, 4, 5]

y₁ = hàng 1 · x = 1×3 + 0×4 + 2×5 = 13
y₂ = hàng 2 · x = 0×3 + 1×4 + 1×5 = 9

y = [13, 9]
```

Ta vừa biến một vector 3 chiều thành vector 2 chiều. Mỗi hàng của ma trận là một "câu hỏi" đặt cho x; mỗi phần tử của y là câu trả lời.

**Chi phí:** m × n phép nhân và gần ngần ấy phép cộng. Với ma trận 5120 × 5120, đó là khoảng 26 triệu phép nhân cho mỗi token.

## 3. Nhân hai ma trận

Nếu có nhiều vector (ví dụ nhiều token), ta xếp chúng thành các hàng của ma trận X kích thước (số token × n), rồi nhân một lần: $Y = X W^\top$. GPU được thiết kế chuyên để làm đúng phép này thật nhanh; trong tiếng Anh gọi là **GEMM** (General Matrix Multiply).

## 4. Lớp tuyến tính (Linear layer)

Trong PyTorch, một lớp `nn.Linear(in_features, out_features)` lưu một ma trận $W$ (out × in) và có thể có thêm vector **bias** $b$:

$$y = x W^\top + b$$

Các số trong $W$ và $b$ là [tham số](tham-so.md) mà mô hình học được. Trong code DeepSeek-V4.1, các dòng như `self.wkv(x)`, `self.wq_a(x)` đều là phép nhân ma trận này.

## 5. Phân rã hạng thấp (low-rank)

Thay vì một ma trận lớn 5120 × 5120 (~26 triệu số), có thể thay bằng **hai ma trận nhỏ nối tiếp**: 5120 → 1280 → 5120. Tổng số tham số chỉ còn 5120×1280 + 1280×5120 ≈ 13 triệu, tức một nửa, và phép tính cũng rẻ bằng nửa. Cái giá là biến đổi bị giới hạn: mọi thông tin phải "chui qua" một nút cổ chai 1280 chiều.

Kỹ thuật này hay được gọi là **LoRA-style** hoặc **low-rank** (hạng thấp). Trong DeepSeek-V4.1:

| Nơi dùng | Nút cổ chai | Tên trong config |
|---|---|---|
| Tạo Query của attention | 5120 → **1280** → 64×512 | `q_lora_rank = 1280` |
| Chiếu đầu ra của attention | 8 nhóm, mỗi nhóm → **1024** → 5120 | `o_lora_rank = 1024`, `o_groups = 8` |

Xem [`Attention.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L766): `qr = self.q_norm(self.wq_a(x))` là bước nén xuống 1280, `q = self.wq_b(qr)` là bước bung ra.

## 6. Ma trận khối chéo (block-diagonal) và phép chiếu theo nhóm

Đầu ra của 64 head attention được chia thành **8 nhóm**; mỗi nhóm chỉ được nhân với ma trận riêng của nhóm đó. Gộp lại ta được một ma trận lớn mà phần lớn là số 0 nằm ngoài các khối trên đường chéo. Lợi ích: ít tham số và ít phép tính hơn chiếu toàn phần. Trong code dùng `torch.einsum("bsgd,grd->bsgr", o, wo_a)` thay vì `Linear` vì lý do này.

## 7. einsum: cách viết gọn mọi phép nhân ma trận

`torch.einsum` cho phép viết phép nhân bằng chuỗi chỉ số. Quy tắc: chỉ số xuất hiện ở đầu vào nhưng **không** có ở đầu ra thì được **cộng dồn** (tức là lấy tích vô hướng theo chiều đó).

| Chuỗi | Ý nghĩa |
|---|---|
| `"ij,j->i"` | nhân ma trận với vector |
| `"ik,kj->ij"` | nhân hai ma trận |
| `"bshd,btd->bsht"` | với mỗi câu b, token s, head h, token cũ t: tích vô hướng theo d (điểm của [indexer](indexer.md)) |
| `"bsgd,grd->bsgr"` | mỗi nhóm g có ma trận riêng (chiếu theo nhóm ở mục 6) |

## Xem thêm

- [Tham số và tham số kích hoạt](tham-so.md)
- [Mạng nơ-ron](mang-no-ron.md): xếp nhiều phép nhân ma trận xen với hàm phi tuyến.
- [Lượng tử hoá](luong-tu-hoa.md): lưu các ma trận bằng ít bit hơn để nhân nhanh hơn.
- [Kernel GPU](kernel-gpu.md): cách GPU thực hiện phép nhân ma trận.

## Nguồn

- 3Blue1Brown, *Essence of linear algebra*, chương "Matrix multiplication as composition": https://www.3blue1brown.com/topics/linear-algebra
- Hu và cộng sự (2021), *LoRA: Low-Rank Adaptation of Large Language Models*: https://arxiv.org/abs/2106.09685
- Tài liệu PyTorch `torch.einsum`: https://pytorch.org/docs/stable/generated/torch.einsum.html

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (3/81): [Softmax](softmax.md)

⬅️ Bài trước: [Vector](vector.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
