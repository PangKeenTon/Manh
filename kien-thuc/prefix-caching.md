# Prefix caching và KV cache lưu bền

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 24/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Prefill và decode](prefill-decode.md) · Bài tiếp: [Phần cứng GPU](phan-cung-gpu.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Nhiều yêu cầu có phần đầu giống hệt nhau (cùng lời nhắc hệ thống, cùng lịch sử hội thoại, cùng tài liệu); lưu lại KV của phần đầu đó để yêu cầu sau dùng lại, khỏi phải prefill lại từ đầu.

**Cần biết trước:** [KV cache](kv-cache.md) · [Prefill và decode](prefill-decode.md)
**Liên quan:** [SWA Bounded Replay](swa-bounded-replay.md) · [Phần cứng GPU](phan-cung-gpu.md)

---

## 1. Ý tưởng

Lượt 1 của cuộc hội thoại tạo KV cho token 1 đến 10.000. Lượt 2 gửi lại cả 10.000 token đó cộng 500 token mới. Nếu KV của 10.000 token đầu còn được lưu, chỉ cần prefill 500 token mới. Phần trùng ở đầu gọi là **prefix**; tìm thấy nó gọi là **cache hit**.

Với agent, mỗi bước gọi công cụ là một lượt mới với prefix gần như y hệt, nên prefix caching tiết kiệm cực lớn. Các API thường tính giá token "cache hit" rẻ hơn hẳn.

## 2. KV cache lưu bền (persistent KV cache)

Để tỉ lệ hit cao, KV phải được giữ **lâu**, lâu hơn thời gian người dùng nghỉ giữa các lượt. HBM không đủ chỗ, nên KV được đẩy xuống SSD. DeepSeek cấu hình SSD đủ lớn để KV nằm đó **hơn 72 giờ** với tải thông thường.

Vấn đề: KV lưu bền tốn dung lượng SSD và băng thông. Đó là lý do V4.1 muốn KV nhỏ.

## 3. Chuyện của SWA KV

Mô hình có [cửa sổ trượt](sliding-window-attention.md) cần thêm **SWA KV** (128 token cuối ở mỗi lớp) tại vị trí tiếp tục.

**Ở V4:** SWA KV được lưu ở hai điểm, cuối prompt và cuối câu trả lời, và theo bài báo chiếm **gần một nửa** dung lượng cache lưu bền. Nhưng SWA KV chỉ có ích trong vài phút của một phiên đang hoạt động; sang lượt mới hay hết phiên là vô dụng. Lưu nó 72 giờ là lãng phí.

**Ở V4.1** (mục 3.2.1):

1. **Không** lưu SWA KV vào cache lưu bền. Nó nằm trong một vùng nhớ phân tán dùng **10% RAM mỗi máy**, giữ chỉ vài phút.
2. KV toàn cục vẫn ở cache lưu bền, giữ ít nhất 72 giờ.
3. Nếu KV toàn cục hit mà SWA KV đã bị xoá, thì tái tạo gần đúng bằng [Encoder SWA Bounded Replay](swa-bounded-replay.md): chỉ chạy lại 128 token.

Kết quả: cache lưu bền của V4.1 chỉ còn **≈ 1/8** của V4, vì bỏ SWA KV giảm gần ½ và KV toàn cục nhỏ đi còn ¼.

## Xem thêm

- [SWA Bounded Replay](swa-bounded-replay.md) · [KV cache](kv-cache.md)

## Nguồn

- Zheng và cộng sự (2023), *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention, tái sử dụng prefix): https://arxiv.org/abs/2312.07104
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 3.2.1.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (25/81): [Phần cứng GPU](phan-cung-gpu.md)

⬅️ Bài trước: [Prefill và decode](prefill-decode.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
