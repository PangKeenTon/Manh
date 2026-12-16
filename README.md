# Manh: học AI qua ba bài báo DeepSeek, từ con số 0

Kho này giải thích bằng tiếng Việt ba bài báo **DeepSeek-V3.2**, **Engram** và **DeepSeek-V4.1** (kèm code), cho người **chưa biết gì về AI**.

Mọi thứ được xếp thành **81 bài đọc, từ dễ đến khó**. Đầu và cuối mỗi bài có nút **⬅️ Bài trước · Bài tiếp ➡️**, nên bạn chỉ cần bấm "Bài tiếp" là đi hết lộ trình, kể cả khi bài nằm ở repo khác.

## 👉 [Bắt đầu đọc: Bài 1 · Vector](kien-thuc/vector.md)

Đã biết Transformer? Nhảy thẳng tới [Bài 22 · KV cache](kien-thuc/kv-cache.md).

---

## Lộ trình 13 chặng

🟢 dễ (không cần biết gì) · 🟡 vừa · 🔴 khó (đọc sau khi xong các chặng trước)

| | Chặng | Bắt đầu từ | Học gì | Bài |
|---|---|---|---|---|
| 🟢 | **1** | [Toán nền](kien-thuc/vector.md) | Vector, ma trận, softmax | 1–4 |
| 🟢 | **2** | [Mạng nơ-ron và huấn luyện](kien-thuc/mang-no-ron.md) | Mô hình "học" thế nào | 5–9 |
| 🟢 | **3** | [Mô hình ngôn ngữ](kien-thuc/token.md) | Chatbot sinh chữ ra sao | 10–13 |
| 🟡 | **4** | [Transformer](kien-thuc/transformer.md) | Khối xây dựng của mọi LLM | 14–21 |
| 🟡 | **5** | [Chạy mô hình trên phần cứng](kien-thuc/kv-cache.md) | KV cache, GPU, lượng tử hóa | 22–31 |
| 🟡 | **6** | [Mixture of Experts](kien-thuc/moe.md) | Nhiều chuyên gia, mỗi token dùng vài | 32–33 |
| 🔴 | **7** | [Attention thưa và bài báo DeepSeek-V3.2](kien-thuc/sliding-window-attention.md) | 📄 Bài báo 1: DeepSeek-V3.2 | 34–47 |
| 🔴 | **8** | [Attention nén của V4.1](kien-thuc/nen-kv.md) | CSA2, CED | 48–53 |
| 🔴 | **9** | [mHC: nhiều luồng residual](kien-thuc/sinkhorn.md) | Nhiều luồng residual | 54–56 |
| 🔴 | **10** | [Engram: bộ nhớ tra bảng](kien-thuc/ham-bam.md) | 📄 Bài báo 2: Engram | 57–69 |
| 🔴 | **11** | [DSpark và thị giác](kien-thuc/dspark.md) | Đoán trước token, đọc ảnh | 70–71 |
| 🔴 | **12** | [Huấn luyện mô hình lớn](kien-thuc/tien-huan-luyen.md) | SFT, RL, chưng cất | 72–78 |
| 🔴 | **13** | [Tổng hợp DeepSeek-V4.1](kien-thuc/deepseek-v41.md) | 📄 Bài báo 3: DeepSeek-V4.1 | 79–81 |

Thời gian: khoảng **13 giờ** tổng cộng, tức chừng **3 tuần × 1 giờ/ngày**. Lịch học chi tiết, lộ trình nhanh 1 ngày, **câu hỏi tự kiểm tra** và **bài tập code** cuối mỗi chặng nằm trong [🗺️ LO_TRINH_DOC.md](LO_TRINH_DOC.md).

---

## Tài liệu khác trong repo

| | Nội dung |
|---|---|
| 💻 [bai-tap/](bai-tap/README.md) | 71 bài tập code theo 13 chặng (Python + NumPy), có chấm tự động và lời giải |
| 🔍 [THAM_DINH.md](THAM_DINH.md) | Ghi chép thẩm định: đã kiểm tra gì, sửa gì, còn giới hạn gì |
| 📚 [kien-thuc/](kien-thuc/README.md) | Mục lục 59 trang kiến thức theo chủ đề (tra cứu khi cần) |
| 📝 [GIAI_THICH_DeepSeek_V4.1_Flash.md](GIAI_THICH_DeepSeek_V4.1_Flash.md) | Bài giải thích liền mạch V4.1 + bảng công thức ↔ dòng code (Bài 80) |
| 📄 [DeepSeek-V4.1-Flash/](DeepSeek-V4.1-Flash/) | Bài báo PDF và code gốc |
| 🖱️ [hoc-deepseek-v41.html](hoc-deepseek-v41.html) | Trang web tương tác (tải về rồi mở bằng trình duyệt) |

## Các repo cùng chuỗi

| Repo | Bài báo | Trong lộ trình |
|---|---|---|
| [hoc-deepseek-v32](https://github.com/PangKeenTon/hoc-deepseek-v32) | DeepSeek-V3.2-Exp: DSA, attention thưa đầu tiên của DeepSeek | Chặng 7 |
| [hoc-engram](https://github.com/PangKeenTon/hoc-engram) | Engram: bộ nhớ có điều kiện (tra bảng n-gram) | Chặng 10 |
