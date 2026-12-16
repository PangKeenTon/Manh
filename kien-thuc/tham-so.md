# Tham số, trọng số và tham số kích hoạt

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 6/81** · Chặng 2: Mạng nơ-ron và huấn luyện · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Mạng nơ-ron](mang-no-ron.md) · Bài tiếp: [Hàm mất mát](ham-mat-mat.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Tham số là những con số mà mô hình học được trong lúc huấn luyện; "mô hình 552 tỷ tham số" nghĩa là có 552 tỷ con số như thế, nhưng mỗi token chỉ dùng một phần nhỏ, gọi là tham số kích hoạt.

**Cần biết trước:** [Ma trận](ma-tran.md)
**Liên quan:** [MoE](moe.md) · [CED](ced.md) · [Gradient descent](gradient-descent.md)

---

## 1. Tham số là gì

Mọi con số nằm trong các ma trận và vector bias của mô hình, và **được thay đổi trong lúc huấn luyện**, đều là tham số. "Trọng số" (weight) là cách gọi khác, thường dùng cho các số trong ma trận.

Phân biệt với **siêu tham số** (hyperparameter): những con số do **người** chọn trước khi huấn luyện, không học được. Ví dụ: số lớp (40), chiều ẩn (5120), tốc độ học (2.6 × 10⁻⁴).

## 2. Đếm tham số của một lớp tuyến tính

Lớp `Linear(5120, 1280)` có ma trận 1280 × 5120 = **6.553.600** tham số. Cộng tất cả các lớp lại ra tổng số tham số của mô hình.

## 3. Tham số tốn bao nhiêu bộ nhớ

| Định dạng | Byte mỗi tham số | 552 tỷ tham số chiếm |
|---|---|---|
| FP32 | 4 | ~2,2 TB |
| BF16 | 2 | ~1,1 TB |
| FP8 | 1 | ~552 GB |
| FP4 | 0,5 | ~276 GB |

Đó là lý do người ta [lượng tử hoá](luong-tu-hoa.md) trọng số. Trong DeepSeek-V4.1, phần lớn trọng số lưu FP8, riêng các expert của MoE lưu FP4 (`"dtype": "fp8"`, `"expert_dtype": "fp4"` trong config).

## 4. Tham số kích hoạt (activated parameters)

Ở mô hình "dày" (dense) truyền thống, mỗi token đi qua **mọi** tham số. Ở mô hình [MoE](moe.md), mỗi token chỉ đi qua vài expert, nên chỉ một phần tham số được dùng. Số tham số thực sự tham gia tính toán cho một token gọi là **tham số kích hoạt**.

- Tổng tham số quyết định mô hình **biết** được bao nhiêu (dung lượng ghi nhớ).
- Tham số kích hoạt quyết định mỗi token **tốn** bao nhiêu phép tính (tốc độ và chi phí).

### Con số của các đời DeepSeek

| Mô hình | Tổng tham số | Kích hoạt / token |
|---|---|---|
| DeepSeek-V3 | 671B | 37B |
| DeepSeek-V4-Flash | 284B | 13B |
| DeepSeek-V4-Pro | 1,6T | 49B |
| **DeepSeek-V4.1-Flash** | **552B** (+196B Engram) | **8B khi prefill / 16B khi decode** |

(B = tỷ, T = nghìn tỷ. Số V4/V4.1 lấy từ Bảng 1 của bài báo V4.1.)

### Vì sao V4.1 có hai con số 8B và 16B

Do kiến trúc [CED](ced.md): khi đọc đầu vào ([prefill](prefill-decode.md)), phần lớn token chỉ cần đi qua 20 lớp encoder, tức khoảng một nửa mô hình. Khi sinh đầu ra (decode), mỗi token mới phải đi qua đủ 40 lớp.

## 5. Tham số Engram: một loại khác

196 tỷ tham số của [Engram](engram.md) là các **bảng tra** chứ không phải ma trận để nhân. Mỗi token chỉ đọc vài hàng trong bảng, nên tuy rất nhiều tham số nhưng gần như không tốn phép tính. Bài báo tách riêng con số này khỏi 552 tỷ tham số "backbone".

## Xem thêm

- [MoE](moe.md): vì sao chỉ một phần tham số được kích hoạt.
- [Gradient descent](gradient-descent.md): tham số được học như thế nào.
- [Lượng tử hoá](luong-tu-hoa.md): lưu tham số bằng ít bit.

## Nguồn

- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, Bảng 1 và mục 4.2.1 (file [PDF](../DeepSeek-V4.1-Flash/DeepSeek_V41_Tech_Report.pdf) trong repo).
- DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*: https://arxiv.org/abs/2412.19437

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (7/81): [Hàm mất mát](ham-mat-mat.md)

⬅️ Bài trước: [Mạng nơ-ron](mang-no-ron.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
