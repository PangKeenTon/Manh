# Đánh giá mô hình (benchmark)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 78/81** · Chặng 12: Huấn luyện mô hình lớn · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Agent](agent.md) · Bài tiếp: [DeepSeek-V4.1 tổng quan](deepseek-v41.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Benchmark là các bộ đề chuẩn để so sánh mô hình. Cần hiểu mỗi bộ đo cái gì, chỉ số nghĩa là gì và hạn chế ra sao, để đọc đúng bảng kết quả của bài báo.

**Liên quan:** [Tiền huấn luyện](tien-huan-luyen.md) · [Agent](agent.md) · [Reasoning effort](reasoning-effort.md)

---

## 1. Chỉ số thường gặp

| Chỉ số | Nghĩa |
|---|---|
| **EM** (Exact Match) | Tỉ lệ câu trả lời khớp chính xác đáp án |
| **Pass@1** | Xác suất lần thử đầu tiên đúng (thường trung bình qua nhiều lần lấy mẫu) |
| **Pass@k** | Có ít nhất một trong $k$ lần thử đúng |
| **Resolved** | Tỉ lệ issue phần mềm được sửa (test ẩn qua) |
| **F1** | Trung bình điều hoà của precision và recall |
| **Rating** (Codeforces) | Điểm Elo so với lập trình viên thi đấu; 3000+ là top rất cao |
| **BPB** (bits per byte) | Số bit trung bình để mã hoá mỗi byte văn bản; **càng thấp càng tốt**, đo độ "hiểu" văn bản |
| **n-shot** | Số ví dụ mẫu đặt trong prompt trước câu hỏi |

## 2. Mô hình nền (Bảng 1)

| Nhóm | Ví dụ | V4-Flash | V4-Pro | **V4.1-Flash** |
|---|---|---|---|---|
| Tham số kích hoạt | | 13B | 49B | **8B/16B** |
| Kiến thức | MMLU-Pro | 68,3 | 73,5 | **74,1** |
| | SimpleQA-verified | 30,1 | **55,2** | 42,3 |
| Mã | HumanEval | 69,5 | 76,8 | **79,4** |
| Toán | MATH | 57,4 | **64,5** | 61,1 |
| Ngữ cảnh dài | LongBench-V2 | 44,7 | **51,5** | 45,2 |
| Đa phương thức | DocVQA | – | – | 95,6 |

Đọc: V4.1-Flash nhỏ hơn nhiều nhưng ngang V4-Pro ở nhiều bài; **kiến thức hiếm** (SimpleQA) và ngữ cảnh dài vẫn kém Pro. Mô hình nhiều tham số hơn nhớ được nhiều sự kiện hơn.

## 3. Sau hậu huấn luyện (Bảng 3, mức Max)

| Benchmark | Đo gì | V4-Flash | **V4.1-Flash** |
|---|---|---|---|
| GPQA Diamond | Câu hỏi khoa học cấp tiến sĩ | 89,9 | 90,9 |
| Codeforces | Lập trình thi đấu | 3289 | **3471** |
| Terminal-Bench 2.1 | Làm việc trong terminal | 82,7 | **90,6** |
| DeepSWE v1.1 | Sửa lỗi trong kho mã thật | 54,4 | **74,2** |
| Automation-Bench | Tự động hoá công việc | 37,7 | **54,8** |
| CyberGym | An ninh mạng | 76,7 | 88,1 |

Bài báo cũng so với các mô hình đóng/mở khác cùng thời; V4.1-Flash dẫn ở một số bài agent nhưng còn khoảng cách ở các bài như HLE và Terminal-Bench 3.0/4.0.

## 4. Cẩn trọng khi đọc benchmark

- **Lách luật (reward hacking):** mô hình có thể khai thác lỗ hổng của môi trường chấm. DeepSeek chặn internet, xoá lịch sử Git, xoá cache build, nhưng vẫn thấy hành vi tìm lỗ hổng.
- **Scaffold ảnh hưởng lớn:** cùng mô hình, đổi scaffold chênh tới 9 điểm (xem [Agent](agent.md)).
- **Mức nỗ lực:** so ở mức Max hay Low cho kết quả rất khác (xem [Reasoning effort](reasoning-effort.md)).
- **Nhiễm dữ liệu:** đề benchmark có thể đã lọt vào dữ liệu huấn luyện.
- **Khung nội bộ:** điểm do chính nhóm phát triển đo; cần kiểm chứng độc lập.

## Xem thêm

- [DeepSeek-V4.1 tổng quan](deepseek-v41.md) · [Agent](agent.md)

## Nguồn

- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 4.3, 5.3, Bảng 1, 3, 4.
- Hendrycks và cộng sự (2020), *MMLU*: https://arxiv.org/abs/2009.03300
- Jimenez và cộng sự (2023), *SWE-bench*: https://arxiv.org/abs/2310.06770

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 12: Huấn luyện mô hình lớn**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-12--huấn-luyện-mô-hình-lớn).

### ➡️ Bài tiếp theo (79/81): [DeepSeek-V4.1 tổng quan](deepseek-v41.md)

⬅️ Bài trước: [Agent](agent.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
