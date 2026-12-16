# SWA Bounded Replay (tái tạo SWA có giới hạn)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 53/81** · Chặng 8: Attention nén của V4.1 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [CED](ced.md) · Bài tiếp: [Sinkhorn](sinkhorn.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Khi thiếu SWA KV (KV cửa sổ trượt), thay vì chạy lại 40 × 128 token để tái tạo chính xác, chỉ chạy lại **128 token cuối** và chấp nhận kết quả gần đúng; thực nghiệm cho thấy chất lượng gần như không đổi. Nhờ đó không cần lưu SWA KV xuống SSD nữa.

**Cần biết trước:** [Sliding window](sliding-window-attention.md) · [Prefix caching](prefix-caching.md) · [CED](ced.md)

---

## 1. Vì sao tái tạo chính xác lại đắt

SWA KV ở lớp $l$ phụ thuộc vào 128 token trước, nhưng mỗi token đó ở lớp $l-1$ lại phụ thuộc 128 token trước nữa… Qua $L$ lớp, muốn có SWA KV chính xác của mọi lớp tại một vị trí, phải chạy lại $L \times n_{\text{win}}$ token: với 40 lớp là 5120 token, qua cả mô hình.

V4 có cơ chế "Zero SWA Caching" (tính lại SWA KV khi thiếu), nhưng theo bài báo V4.1, tái tạo chính xác tốn đến mức không dùng được trong thực tế.

## 2. Ý tưởng

Bắt đầu chạy lại từ vị trí $s$ (128 token trước điểm cần). Query ở vị trí $i$ chỉ được nhìn SWA key trong:

$$\big[\max(s,\ i - W + 1),\ i\big]$$

tức là **cắt** cửa sổ tại điểm bắt đầu chạy lại. Trạng thái thu được là xấp xỉ, nhưng thực nghiệm cho thấy gần như không ảnh hưởng chất lượng.

## 3. Hai nơi áp dụng

### Encoder SWA Bounded Replay

**Khi nào:** một yêu cầu mới **hit** KV toàn cục trong cache lưu bền, nhưng SWA KV của encoder đã bị xoá.
**Làm gì:** chạy lại **128 token cuối** của phần prefix đã cache, cùng với phần đuôi chưa cache.

- Token chạy lại chỉ tái tạo SWA KV, **không** tính lại hay ghi đè KV toàn cục đã có.
- Phần đuôi mới tạo cả KV toàn cục lẫn SWA KV.

**Tác dụng:** prefix caching chỉ còn phụ thuộc KV toàn cục, nên **SWA KV được bỏ khỏi cache lưu bền** (trước đó chiếm gần một nửa dung lượng).

### Decoder SWA Bounded Replay

**Khi nào:** **mọi** lần prefill (do [CED](ced.md)).
**Làm gì:** lấy đầu ra encoder của **128 token cuối** prompt, chạy qua 20 lớp decoder với cùng cách cắt cửa sổ, để tạo SWA KV của decoder.

- SWA KV này chỉ dùng cho **decode**, không lưu cho prefix caching.
- **Tác dụng:** prefill chỉ cần chạy decoder trên 128 token thay vì cả prompt, nên tổng prefill giảm gần một nửa.
- Để an toàn, việc chạy lại này được **mô phỏng trong hậu huấn luyện**, để mô hình thích nghi.

## 4. Hệ quả cho hệ thống (mục 3.2.1)

| | V4 | V4.1 |
|---|---|---|
| SWA KV nằm ở | Cache lưu bền trên SSD (hai điểm: cuối prompt và cuối câu trả lời) | Vùng nhớ phân tán, **10% RAM** mỗi máy, giữ **vài phút** |
| KV toàn cục nằm ở | Cache lưu bền | Cache lưu bền, **≥ 72 giờ** |
| Khi hit toàn cục nhưng thiếu SWA | Tính lại chính xác (đắt) | Bounded Replay (128 token) |
| Dung lượng cache lưu bền | 1 | **≈ 1/8** |

Bài báo gọi Bounded Replay là "nền móng" của thiết kế: nó biến một lần "miss" vốn rất tệ thành một suy giảm nhẹ và rẻ.

## 5. Trong code

Không có trong code mẫu công khai: đây là tối ưu của hệ thống phục vụ. Có thể hình dung dựa trên [`get_window_topk_idxs`](../DeepSeek-V4.1-Flash/inference/model.py#L410): Bounded Replay tương đương bắt đầu một lần prefill mới (`start_pos = 0`) trên 128 token cuối, với KV toàn cục đã có sẵn.

## Xem thêm

- [Prefix caching](prefix-caching.md) · [CED](ced.md) · [Sliding window](sliding-window-attention.md)

## Nguồn

- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.2, 3.2.1, 3.2.2.
- Chen và cộng sự (2025), *PowerAttention* (tầm nhìn thực tế của SWA nhỏ hơn lý thuyết): https://arxiv.org/abs/2503.03588

<!-- lo-trinh:bottom:start -->
---

📝 Bạn vừa đọc xong **Chặng 8: Attention nén của V4.1**. Trước khi đi tiếp, hãy thử [câu hỏi tự kiểm tra và bài tập code của chặng này](../LO_TRINH_DOC.md#chặng-8--attention-nén-của-v41).

### ➡️ Bài tiếp theo (54/81): [Sinkhorn](sinkhorn.md)

⬅️ Bài trước: [CED](ced.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
