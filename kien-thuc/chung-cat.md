# Chưng cất (distillation) và On-Policy Distillation (OPD)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 75/81** · Chặng 12: Huấn luyện mô hình lớn · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Học tăng cường](hoc-tang-cuong.md) · Bài tiếp: [Reasoning effort](reasoning-effort.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Cho mô hình "học trò" bắt chước **toàn bộ phân phối xác suất** của các mô hình "thầy". Ở OPD, học trò tự viết câu trả lời, rồi thầy chấm từng token mà học trò đã viết. V4.1 dùng bước này cuối cùng, với **hơn 40 mô hình thầy**.

**Cần biết trước:** [Softmax](softmax.md) · [Hàm mất mát](ham-mat-mat.md) · [Học tăng cường](hoc-tang-cuong.md)

---

## 1. Chưng cất cổ điển

Thay vì chỉ học "đáp án đúng là token A" (nhãn cứng), học trò học **cả phân phối** của thầy, ví dụ "A 70%, B 25%, C 5%" (nhãn mềm). Nhãn mềm chứa nhiều thông tin hơn: B gần đúng, C sai hẳn.

$$\mathcal{L}_{\text{KD}} = \text{KL}\big(P_{\text{thầy}} \,\|\, P_{\text{trò}}\big) = \sum_v P_{\text{thầy}}(v) \log \frac{P_{\text{thầy}}(v)}{P_{\text{trò}}(v)}$$

## 2. Off-policy và on-policy

| | Off-policy (cổ điển) | **On-policy (OPD)** |
|---|---|---|
| Ai viết câu trả lời | Thầy | **Học trò** |
| Thầy làm gì | Cung cấp văn bản để chép | Chấm phân phối ở **từng token học trò viết** |
| Vấn đề | Học trò chỉ thấy đường đi "hoàn hảo"; khi tự sai một bước thì lạc vào tình huống chưa gặp (lệch phân phối) | Học trò học cách sửa chính sai lầm của mình |

OPD thường dùng **reverse KL** $\text{KL}(P_{\text{trò}} \| P_{\text{thầy}})$ trên chuỗi học trò sinh, có thể xem như RL với phần thưởng dày đặc ở mọi token.

## 3. OPD trong DeepSeek-V4.1

- **Bước cuối** của hậu huấn luyện, trên dữ liệu **mọi lĩnh vực**.
- **Hơn 40 mô hình thầy**: mỗi lĩnh vực một thầy tốt nhất (có thể là checkpoint từ các giai đoạn phát triển khác nhau, kiến trúc khác nhau).
- **Toàn bộ từ vựng** (full-vocabulary): so sánh trên mọi token trong từ điển, không chỉ top vài token.
- Chạy **bất đồng bộ** như RL; có thể thay hỗn hợp dữ liệu và thầy giữa chừng mà không làm gián đoạn.

**Vì sao cần:** RL riêng cho từng lĩnh vực tạo ra nhiều "chuyên gia" (toán, mã, agent…). OPD gộp chúng vào **một** mô hình duy nhất.

## Xem thêm

- [Học tăng cường](hoc-tang-cuong.md) · [SFT](sft.md)

## Nguồn

- Hinton và cộng sự (2015), *Distilling the Knowledge in a Neural Network*: https://arxiv.org/abs/1503.02531
- Gu và cộng sự (2024), *MiniLLM*: https://arxiv.org/abs/2306.08543
- Agarwal và cộng sự (2024), *On-Policy Distillation of Language Models*: https://arxiv.org/abs/2306.13649
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 5.2.4.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (76/81): [Reasoning effort](reasoning-effort.md)

⬅️ Bài trước: [Học tăng cường](hoc-tang-cuong.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
