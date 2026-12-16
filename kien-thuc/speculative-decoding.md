# Speculative decoding (giải mã suy đoán) và MTP

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 31/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Song song hóa](song-song-hoa.md) · Bài tiếp: [MoE](moe.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Một bộ đoán nhỏ và nhanh viết nháp vài token tiếp theo; mô hình lớn kiểm tra cả bản nháp trong **một** lần chạy và giữ phần đúng. Kết quả giống hệt như để mô hình lớn tự sinh, nhưng nhanh hơn.

**Cần biết trước:** [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md) · [Prefill và decode](prefill-decode.md) · [Lấy mẫu](lay-mau.md)
**Trang chi tiết của V4.1:** [DSpark](dspark.md)

---

## 1. Vì sao có lợi

Ở giai đoạn decode, GPU chủ yếu **chờ đọc bộ nhớ** (xem [Phần cứng GPU](phan-cung-gpu.md)). Kiểm tra 5 token cùng lúc tốn gần bằng sinh 1 token, vì trọng số chỉ cần đọc một lần cho cả 5. Nếu đoán đúng phần lớn, ta được nhiều token cho mỗi lần chạy mô hình lớn.

## 2. Quy trình

1. Bộ nháp đề xuất k token: $d_1, \dots, d_k$.
2. Mô hình lớn chạy **một lần** trên `[ngữ cảnh, d_1, …, d_k]`, ra xác suất ở mọi vị trí.
3. Duyệt từ trái sang: chấp nhận $d_i$ nếu khớp (với lấy mẫu thì dùng một phép thử ngẫu nhiên đặc biệt bảo đảm phân phối đầu ra **đúng y hệt** mô hình lớn).
4. Tại token đầu tiên bị từ chối, lấy token của mô hình lớn thay vào; bỏ phần nháp phía sau.

### Ví dụ

```
Ngữ cảnh: "Hôm nay trời"
Nháp:      rất | đẹp | và | nắng | nhẹ
Mô hình lớn: rất ✓ | đẹp ✓ | và ✓ | mát ✗ (thay "nắng")
→ được 4 token ("rất đẹp và mát") sau 1 lần chạy mô hình lớn
```

Tốc độ tăng phụ thuộc vào **tỉ lệ chấp nhận** và chi phí của bộ nháp.

## 3. Các kiểu bộ nháp

| Kiểu | Mô tả |
|---|---|
| Mô hình nhỏ riêng | Một LLM nhỏ cùng tokenizer |
| **MTP** (multi-token prediction) | Các khối nhỏ gắn vào mô hình chính, dùng trạng thái ẩn của nó để đoán token sau nữa. DeepSeek-V3 dùng MTP, **huấn luyện cùng** mô hình chính suốt tiền huấn luyện, vừa làm mục tiêu phụ vừa làm bộ nháp |
| **DSpark** (V4.1) | 3 khối, đoán **5 token song song** + Markov head + confidence head + bộ lập lịch theo độ tin cậy; huấn luyện **sau** tiền huấn luyện |

## 4. Bán tự hồi quy (semi-autoregressive)

Bộ nháp tự hồi quy thuần đoán từng token một nên chậm. DSpark đoán 5 vị trí trong **một** lần chạy (song song), rồi dùng một "Markov head" rất nhẹ để token nháp sau biết token nháp trước. Đây là kiểu **bán tự hồi quy**: song song phần nặng, tuần tự phần nhẹ.

## 5. Kiểm tra bao nhiêu token là vừa

Kiểm tra càng nhiều token nháp thì càng tốn, mà token càng xa càng dễ sai. DSpark có **confidence head** ước lượng xác suất mỗi token nháp được chấp nhận, từ đó ước lượng xác suất "cả đoạn đầu sống sót". Bộ lập lịch kết hợp ước lượng đó với đường cong thông lượng đo sẵn của máy chủ để chọn độ dài kiểm tra cho từng yêu cầu, sao cho tổng số token/giây của hệ thống là lớn nhất ở mức tải hiện tại.

## Xem thêm

- [DSpark](dspark.md) · [Prefill và decode](prefill-decode.md)

## Nguồn

- Leviathan, Kalman, Matias (2023), *Fast Inference from Transformers via Speculative Decoding*: https://arxiv.org/abs/2211.17192
- Chen và cộng sự (2023), *Accelerating Large Language Model Decoding with Speculative Sampling*: https://arxiv.org/abs/2302.01318
- Gloeckle và cộng sự (2024), *Better & Faster Large Language Models via Multi-token Prediction*: https://arxiv.org/abs/2404.19737
- DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*, mục MTP: https://arxiv.org/abs/2412.19437
- Cheng và cộng sự (2026), *DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation*, arXiv:2607.05147.

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 5: Chạy mô hình trên phần cứng**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-5--chạy-mô-hình-trên-phần-cứng).

### ➡️ Bài tiếp theo (32/81): [MoE](moe.md)

⬅️ Bài trước: [Song song hóa](song-song-hoa.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
