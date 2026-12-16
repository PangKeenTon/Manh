# SFT (Supervised Fine-Tuning, tinh chỉnh có giám sát)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 73/81** · Chặng 12: Huấn luyện mô hình lớn · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Tiền huấn luyện](tien-huan-luyen.md) · Bài tiếp: [Học tăng cường](hoc-tang-cuong.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Sau tiền huấn luyện, cho mô hình học tiếp trên các **cuộc hội thoại mẫu chất lượng cao** (câu hỏi kèm câu trả lời tốt), để mô hình nền biết đọc định dạng hội thoại, làm theo chỉ dẫn, suy nghĩ trong `<think>` và gọi công cụ.

**Cần biết trước:** [Tiền huấn luyện](tien-huan-luyen.md) · [Hàm mất mát](ham-mat-mat.md)
**Tiếp theo:** [Học tăng cường](hoc-tang-cuong.md)

---

## 1. Công thức

Vẫn là đoán token tiếp theo, nhưng **chỉ tính loss trên phần trả lời** của trợ lý:

$$\mathcal{L}_{\text{SFT}} = -\sum_{t \in \text{trả lời}} \log P_\theta(y_t \mid \text{prompt}, y_{<t})$$

Phần prompt (hệ thống, người dùng, kết quả công cụ) được che: mô hình không cần học cách "viết như người dùng".

## 2. Dữ liệu hội thoại trông thế nào

Mỗi mô hình có **mẫu hội thoại** (chat template) riêng. DeepSeek-V4.1 ([encoding.py](../DeepSeek-V4.1-Flash/encoding/encoding.py)):

```
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, ...)

Bạn là trợ lý hữu ích.<｜User｜>2+2 bằng mấy?<｜Assistant｜><think>Cộng đơn giản.</think>2 + 2 = 4.<｜end▁of▁sentence｜>
```

| Thành phần | Ý nghĩa |
|---|---|
| `<｜System｜>` | Chỉ dẫn hệ thống; V4.1 cho phép chèn **giữa** hội thoại |
| `Reasoning Effort: N` | Mức nỗ lực suy nghĩ (xem [Reasoning effort](reasoning-effort.md)) |
| `<think>…</think>` | Phần suy nghĩ; ở chế độ `chat` thì bỏ |
| `<｜DSML｜ calls>…` | Khối gọi công cụ (xem [Agent](agent.md)) |

Định dạng phải khớp **đúng từng ký tự** giữa huấn luyện và lúc dùng; sai một khoảng trắng có thể làm mô hình kém đi.

## 3. Vai trò trong V4.1

Bài báo nói quy trình hậu huấn luyện là **chuẩn**: SFT → RL → OPD, **không đổi thuật toán**. Toàn bộ công sức dồn vào **dữ liệu và môi trường** (tổng hợp nhiệm vụ, xây môi trường agent). Kết luận của họ: ở giai đoạn hiện tại, cải thiện pipeline dữ liệu và môi trường đem lại nhiều lợi ích hơn nhiều so với thuật toán mới.

## Xem thêm

- [Học tăng cường](hoc-tang-cuong.md) · [Chưng cất](chung-cat.md) · [Agent](agent.md)

## Nguồn

- Ouyang và cộng sự (2022), *Training language models to follow instructions (InstructGPT)*: https://arxiv.org/abs/2203.02155
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 5.1; [encoding/README.md](../DeepSeek-V4.1-Flash/encoding/README.md).

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (74/81): [Học tăng cường](hoc-tang-cuong.md)

⬅️ Bài trước: [Tiền huấn luyện](tien-huan-luyen.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
