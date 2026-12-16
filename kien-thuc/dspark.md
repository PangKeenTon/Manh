# DSpark (bộ nháp cho giải mã suy đoán)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 70/81** · Chặng 11: DSpark và thị giác · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Engram trong V4.1](engram.md) · Bài tiếp: [Vision Transformer](vision-transformer.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** DSpark là một mô hình nhỏ 3 lớp gắn trên mô hình chính, đoán trước **5 token** một lúc; mô hình chính chỉ cần một lần chạy để kiểm tra và giữ lại phần đúng. Một "đầu tự tin" và bộ lập lịch quyết định nên đưa bao nhiêu token nháp đi kiểm tra.

**Cần biết trước:** [Speculative decoding](speculative-decoding.md) · [Lấy mẫu](lay-mau.md) · [Prefill và decode](prefill-decode.md)
**Liên quan:** [Sliding window](sliding-window-attention.md) · [MoE](moe.md)

---

## 1. Bối cảnh

Trong [speculative decoding](speculative-decoding.md), một bộ nháp rẻ đoán $k$ token, mô hình lớn kiểm tra $k$ token đó trong **một** lần chạy, giữ phần tiền tố đúng. V3 dùng MTP (dự đoán nhiều token, huấn luyện cùng mô hình chính). V4.1 thay bằng **DSpark**.

## 2. Kiến trúc

| Thành phần | Chi tiết |
|---|---|
| Đầu vào | Trạng thái ẩn của mô hình chính ở lớp **37, 38, 39** (ghép lại, chiếu xuống 5120) + token cuối |
| Thân | **3 khối Transformer**, attention [cửa sổ trượt](sliding-window-attention.md) 128 token, MoE 128 chuyên gia chọn 3 |
| Đầu ra cơ bản | Logit cho **5 vị trí nháp** cùng lúc (bán tự hồi quy) |
| **Đầu Markov** | Embedding hạng thấp (256 chiều) của token vừa chọn → cộng bias vào logit vị trí sau |
| **Đầu tự tin** | Dự đoán xác suất chấp nhận của từng vị trí |

### Bán tự hồi quy (semi-autoregressive)

- **Tự hồi quy hoàn toàn:** 5 lần chạy cho 5 token, chậm.
- **Song song hoàn toàn:** 1 lần chạy cho 5 vị trí, nhưng vị trí 3 không biết vị trí 2 đã chọn gì, dễ ra cụm vô lý ("New York" có thể thành "New Jersey York").
- **DSpark:** thân 3 khối chạy **một lần** cho cả 5 vị trí (đầu vào: token thật + 4 token "nhiễu" giữ chỗ). Sau đó đầu Markov rất nhẹ chạy tuần tự: chọn token 1, đầu Markov sửa logit vị trí 2, chọn token 2… Tuần tự nhưng chỉ ở phần rất rẻ.

## 3. Lập lịch kiểm tra theo độ tự tin

Đầu tự tin cho $c_i \approx P(\text{token } i \text{ được chấp nhận} \mid 1..i\!-\!1 \text{ đúng})$, suy ra xác suất **tiền tố sống sót**:

$$S_k = \prod_{i=1}^{k} c_i$$

Số token kỳ vọng được chấp nhận nếu gửi $k$ token đi kiểm tra là $\sum_{i \le k} S_i$. Nhưng gửi nhiều thì lần kiểm tra tốn hơn, nhất là khi máy chủ đang bận. Bộ lập lịch kết hợp $S_k$ với **đường cong thông lượng đã đo** của máy để chọn $k$ cho **từng yêu cầu**, tối đa hoá tổng token/giây toàn hệ thống.

### Ví dụ

```
c = [0.95, 0.9, 0.8, 0.5, 0.4]
S = [0.95, 0.855, 0.684, 0.342, 0.137]
k=3: kỳ vọng 2.49 token; k=5: 2.97 token
Máy rảnh → chọn 5;  máy bận (mỗi token kiểm tra thêm đắt) → có thể chọn 3.
```

## 4. Huấn luyện

1. Sau tiền huấn luyện: **đóng băng** mô hình chính, chỉ huấn luyện DSpark.
2. Trong hậu huấn luyện: tiếp tục huấn luyện DSpark cùng mô hình chính, **không** truyền gradient của DSpark ngược vào mô hình chính. DSpark luôn theo kịp "chính sách" đang thay đổi, nên tăng tốc được cả phục vụ thật lẫn sinh dữ liệu khi [RL](hoc-tang-cuong.md).

## 5. Trong code

- [`DSparkBlock`](../DeepSeek-V4.1-Flash/inference/model.py#L1103): khối Transformer cùng kiểu với khối chính (có mHC); `forward_embed` tạo đầu vào `[token, nhiễu, nhiễu, nhiễu, nhiễu]` (`dspark_noise_token_id`).
- `DSparkAttention`: mỗi vị trí nháp nhìn 128 KV gần nhất (từ trạng thái của mô hình chính) và các vị trí trong khối nháp (`get_dspark_topk_idxs`).
- `forward_head`: vòng lặp 5 bước với `markov_head`, rồi `confidence_head`.
- [`Transformer.forward`](../DeepSeek-V4.1-Flash/inference/model.py#L1268) thu `main_hiddens` ở lớp 37–39; `forward_spec` chạy DSpark.
- ⚠️ [`generate.py`](../DeepSeek-V4.1-Flash/inference/generate.py#L29) công khai **không** dùng DSpark: nó sinh từng token một. Logic kiểm tra và lập lịch nằm ở hệ thống phục vụ thật.

## Xem thêm

- [Speculative decoding](speculative-decoding.md) · [Lấy mẫu](lay-mau.md)

## Nguồn

- Cheng và cộng sự (2026), *DSpark: Confidence-scheduled speculative decoding*, arXiv:2607.05147.
- Leviathan và cộng sự (2023), *Fast Inference from Transformers via Speculative Decoding*: https://arxiv.org/abs/2211.17192
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.4.3.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (71/81): [Vision Transformer](vision-transformer.md)

⬅️ Bài trước: [Engram trong V4.1](engram.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
