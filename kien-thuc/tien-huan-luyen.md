# Tiền huấn luyện (pre-training)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 72/81** · Chặng 12: Huấn luyện mô hình lớn · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Vision Transformer](vision-transformer.md) · Bài tiếp: [SFT](sft.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Giai đoạn đầu và tốn kém nhất: cho mô hình đọc hàng chục nghìn tỷ token (văn bản, mã, ảnh) với một nhiệm vụ duy nhất là **đoán token tiếp theo**. Kết quả là một "mô hình nền" (base model) có kiến thức rộng nhưng chưa biết trò chuyện hay làm theo chỉ dẫn.

**Cần biết trước:** [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md) · [Hàm mất mát](ham-mat-mat.md) · [Gradient descent](gradient-descent.md) · [Optimizer](optimizer.md)
**Tiếp theo:** [SFT](sft.md) → [Học tăng cường](hoc-tang-cuong.md) → [Chưng cất](chung-cat.md)

---

## 1. Mục tiêu

Cực tiểu hoá **cross-entropy** khi đoán token tiếp theo trên toàn bộ dữ liệu:

$$\mathcal{L} = -\frac{1}{N}\sum_{t=1}^{N} \log P_\theta(x_t \mid x_{<t})$$

Không cần ai gán nhãn: chính văn bản là "đáp án". Để đoán tốt, mô hình buộc phải học ngữ pháp, sự kiện, logic, cách viết mã…

## 2. Dữ liệu của DeepSeek-V4.1

| Khía cạnh | Chi tiết |
|---|---|
| Tổng | **45 nghìn tỷ (45T) token** đa phương thức |
| Tỉ lệ | Văn bản thuần : đa phương thức = **7 : 1** |
| Lọc văn bản | Bỏ nội dung do mô hình yếu sinh ra và bản dịch máy kém, coi là "trùng lặp ngầm" (chỉ diễn đạt lại thông tin có sẵn) |
| Mã nguồn | Bổ sung mã mới từ các kho, commit, thư viện mã nguồn mở gần đây |
| Ảnh–văn bản | Ảnh + alt text, lọc theo độ liên quan, khử trùng theo ngữ nghĩa ảnh |
| Xen kẽ ảnh–chữ | Từ web và PDF, lọc theo nhiều tầng (rẻ trước, đắt sau), chấm chất lượng bằng SmolVLM |
| Chuyên biệt | Định vị đối tượng, OCR, kiến thức hiếm, cặp ảnh–mã, quỹ đạo dùng máy tính |
| Đóng gói | Ghép tài liệu vào chuỗi gần như không phải đệm (tỉ lệ đệm ≤ $10^{-4}$) |

## 3. Lịch huấn luyện

```
Learning rate
2.6e-4 ┤  ________________________________
       │ /                                \
       │/                                  \______________
2.6e-5 ┤                                    (cosine)
       └──┬───────────────────────────┬─────┬──────────┬──→ token
          2000 bước                   28T   40T        45T
Độ dài chuỗi: 64K ─────────────── 34T → 1M ──────────────
```

- **Batch** cố định: 100,6 triệu token mỗi bước.
- **Attention thưa ngay từ đầu** ở 64K (không có giai đoạn attention dày).
- **Mở rộng ngữ cảnh** lên 1M ở mốc 34T (dùng [YaRN](rope.md) cho RoPE).
- **Optimizer:** [Muon](muon.md) (theo head cho Q/K) cho ma trận; AdamW cho trọng số chuẩn hoá; [cập nhật cân bằng Sinkhorn](sinkhorn.md) cho embedding, đầu ra và bảng Engram.
- **ViT** đóng băng đến lúc learning rate bắt đầu giảm.
- **Cân bằng tải:** tốc độ cập nhật bias 0,001 (xem [Cân bằng tải](can-bang-tai.md)).
- Theo bài báo: **không có sự cố mất ổn định** nào trong suốt quá trình.

## 4. Chi phí ước tính

Quy tắc thô: FLOPs ≈ $6 \times N_{\text{kích hoạt}} \times D$. Với khoảng 16B tham số kích hoạt và 45T token: $6 \times 16 \cdot 10^9 \times 45 \cdot 10^{12} \approx 4{,}3 \times 10^{24}$ FLOPs. Thực tế thấp hơn vì phần lớn token khi huấn luyện vẫn qua cả 40 lớp, nhưng không có attention dày. Đây chỉ là bậc độ lớn.

## 5. Kết quả mô hình nền (Bảng 1)

V4.1-Flash-Base (8B/16B kích hoạt) **ngang V4-Pro-Base** (49B kích hoạt) về kiến thức và vượt ở nhiều bài mã/toán: MMLU-Pro 74,1 so với 73,5; HumanEval 79,4 so với 76,8. Xem [Đánh giá](danh-gia.md).

## Xem thêm

- [SFT](sft.md) · [Optimizer](optimizer.md) · [Song song hoá](song-song-hoa.md) · [Đánh giá](danh-gia.md)

## Nguồn

- Kaplan và cộng sự (2020), *Scaling Laws for Neural Language Models*: https://arxiv.org/abs/2001.08361
- Hoffmann và cộng sự (2022), *Chinchilla*: https://arxiv.org/abs/2203.15556
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 4.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (73/81): [SFT](sft.md)

⬅️ Bài trước: [Vision Transformer](vision-transformer.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
