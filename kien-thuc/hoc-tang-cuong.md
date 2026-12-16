# Học tăng cường (RL, reinforcement learning) cho LLM

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 74/81** · Chặng 12: Huấn luyện mô hình lớn · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [SFT](sft.md) · Bài tiếp: [Chưng cất](chung-cat.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Cho mô hình tự làm bài nhiều lần, **chấm điểm** kết quả (đúng/sai, test có qua không…), rồi tăng xác suất của những lời giải được điểm cao hơn mức trung bình. Mô hình học từ **kết quả** của chính nó thay vì bắt chước lời giải mẫu.

**Cần biết trước:** [SFT](sft.md) · [Lấy mẫu](lay-mau.md) · [Gradient descent](gradient-descent.md)
**Liên quan:** [Reasoning effort](reasoning-effort.md) · [Agent](agent.md) · [Chưng cất](chung-cat.md)

---

## 1. Từ vựng cơ bản

| Thuật ngữ | Nghĩa trong LLM |
|---|---|
| **Chính sách** (policy) $\pi_\theta$ | Chính mô hình: phân phối xác suất trên câu trả lời |
| **Rollout** | Một lần mô hình làm bài từ đầu đến cuối (có thể gồm nhiều lượt dùng công cụ) |
| **Phần thưởng** (reward) $r$ | Điểm cho rollout: 1 nếu đáp án đúng, tỉ lệ test qua… |
| **Lợi thế** (advantage) $A$ | Rollout này tốt hơn **mức trung bình** bao nhiêu |
| **Môi trường** | Nơi mô hình hành động: container có mã nguồn, terminal, công cụ giả lập… |

## 2. GRPO (từ DeepSeekMath, dùng từ R1)

Với mỗi đề $x$, lấy mẫu một **nhóm** $G$ câu trả lời, chấm điểm $r_1..r_G$. Lợi thế = điểm trừ trung bình nhóm (thường chia độ lệch chuẩn):

$$A_j = \frac{r_j - \text{mean}(r_{1..G})}{\text{std}(r_{1..G})}$$

Cập nhật để tăng xác suất câu trả lời có $A_j > 0$ và giảm nếu $A_j < 0$:

$$\mathcal{L} = -\frac{1}{G}\sum_j \frac{1}{|z_j|}\sum_t \min\!\Big(\rho_{j,t} A_j,\ \text{clip}(\rho_{j,t}, 1\!\pm\!\epsilon) A_j\Big), \quad \rho = \frac{\pi_\theta}{\pi_{\text{cũ}}}$$

(Công thức gốc trong DeepSeekMath còn một số hạng $-\beta\, D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ để giữ mô hình không đi quá xa mô hình tham chiếu. Ở đây lược bỏ cho gọn.)

**Ưu điểm:** không cần mạng "critic" riêng để ước lượng giá trị (như PPO), vì nhóm tự làm mốc so sánh.

### Ví dụ

```
Đề: 1 bài toán. Lấy 4 lời giải: đúng, sai, đúng, sai → r = [1, 0, 1, 0]
mean = 0.5, std = 0.5 → A = [+1, −1, +1, −1]
→ đẩy xác suất 2 lời giải đúng lên, 2 lời giải sai xuống.
Nếu cả 4 đều đúng: A = 0 hết → không học gì (bài quá dễ).
```

Vì vậy cần **hiệu chỉnh độ khó**: đề quá dễ hoặc quá khó đều không cho tín hiệu.

## 3. RL trong DeepSeek-V4.1

### Nhiệm vụ tổng hợp quy mô lớn

Mỗi nhiệm vụ là một bộ ba **(đề bài, môi trường, hệ thống kiểm chứng)**, được đánh giá theo **độ khó** và **độ đúng**. Chính mô hình được huấn luyện để **tự tạo nhiệm vụ**, với độ khó và độ đúng làm phần thưởng.

- **Agent tổng quát:** từ dữ liệu tương tác người dùng nội bộ và đối tác (tự nguyện), dựng các **công cụ giả lập** mô phỏng SaaS, hệ thống doanh nghiệp; tái hiện các lỗi mô hình từng mắc để RL nhắm vào điểm yếu.
- **Agent lập trình:** từ phiên coding khó và kho GitHub đủ số sao. Một chuỗi agent chuyên biệt: kiểm tra dự án build/chạy được không → chọn commit làm điểm xuất phát → thiết kế hướng làm và điểm kiểm tra (fail-to-pass, pass-to-pass) → dựng container, xoá dấu vết lộ đáp án → nhiều agent thử giải → agent kiểm định soi lỗi và rủi ro "lách luật" → agent sửa chữa.

### Mở rộng

- Tăng **tính toán RL** (số bước) và **số loại scaffold** (bộ khung agent); hiệu năng tiếp tục tăng.
- **Gộp mô hình** (model merging) từ nhiều lần chạy RL khác nhau rồi chạy tiếp, cộng dồn cải tiến.
- **DSec:** nền tảng sandbox chạy **hàng triệu** container đồng thời cho rollout.

### RL bất đồng bộ

Vấn đề: vài rollout rất dài làm cả lô phải chờ (**đuôi dài**). Giải pháp:

- Rollout và huấn luyện **dùng chung GPU**, chia thời gian.
- **Gửi theo mẫu:** đủ số mẫu cho một nhóm GRPO là gửi đề mới, bất kể mẫu từ nhóm nào.
- Khi đủ dữ liệu, huấn luyện **ngắt** rollout ngay ở ranh giới token; KV cache và định tuyến MoE được lưu lại để chạy tiếp với checkpoint mới, không phải prefill lại.
- **Routing replay:** mẫu trải qua nhiều checkpoint thì nối định tuyến chuyên gia của từng đoạn.
- Chống lệch: giới hạn tỉ lệ dữ liệu "cũ" (off-policy), che loss của token quá cũ, bỏ bớt mẫu ngắn về sớm (vì mẫu ngắn xong trước sẽ áp đảo lô đầu).

## 4. Hiểu lầm thường gặp

- **"RL dạy kiến thức mới"** Chủ yếu RL khai thác và mài giũa khả năng đã có từ tiền huấn luyện, dạy *cách dùng* (suy luận dài, tự kiểm tra, dùng công cụ).
- **"Phần thưởng càng đơn giản càng an toàn"** Mô hình rất giỏi tìm **lỗ hổng** trong hệ thống chấm (reward hacking). Bài báo ghi nhận khi đánh giá, mô hình từng dịch ngược gói Ubuntu để tìm lỗ hổng trong CyberGym.

## Xem thêm

- [Reasoning effort](reasoning-effort.md) · [Chưng cất](chung-cat.md) · [Agent](agent.md)

## Nguồn

- Shao và cộng sự (2024), *DeepSeekMath* (GRPO): https://arxiv.org/abs/2402.03300
- DeepSeek-AI (2025), *DeepSeek-R1*: https://arxiv.org/abs/2501.12948
- Schulman và cộng sự (2017), *PPO*: https://arxiv.org/abs/1707.06347
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 5.1, 5.2.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (75/81): [Chưng cất](chung-cat.md)

⬅️ Bài trước: [SFT](sft.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
