# Ghi chép thẩm định nội dung

> **Tóm tắt một câu:** Nội dung của ba repo đã được đối chiếu với văn bản gốc của ba bài báo, code gốc và tài liệu tham khảo. Các con số, công thức và trích dẫn quan trọng đều khớp. Lần rà soát tháng 12/2026 sửa 2 lỗi trong ví dụ và bổ sung 2 lưu ý.

Người thẩm định là chính AI đã viết nội dung (Claude). Đây là **tự kiểm tra có hệ thống**, chưa phải thẩm định độc lập của chuyên gia. Xem phần "Giới hạn" ở cuối.

## 1. Đã kiểm tra những gì, bằng cách nào

| Hạng mục | Cách kiểm tra | Kết quả |
|---|---|---|
| Trích dẫn (mã arXiv) | 6 bài năm 2026: đối chiếu với danh mục tham khảo của bài báo V4.1. ~70 bài kinh điển: đối chiếu cặp tên bài và mã. | Tất cả khớp |
| Số "mục X.Y", "Hình N", "Bảng N" của bài báo V4.1 | Đối chiếu với tiêu đề mục và chú thích hình/bảng trong bài báo | Tất cả khớp |
| Con số trong các trang V4.1 | Script lọc mọi con số không xuất hiện trong bài báo, rồi xem tay từng số: số tự tính thì tính lại, số trích thì tra nguồn | Khớp, trừ 1 lỗi (mục 2) |
| Bảng benchmark | So từng ô với Bảng 1 và Bảng 3 của bài báo | Khớp |
| Repo hoc-deepseek-v32 | Như trên, đối chiếu với bài báo V3.2 và `config_671B_v3.2.json` | Khớp |
| Repo hoc-engram | Như trên, đối chiếu với bài báo Engram và `engram_demo_v1.py` | Khớp |
| Phép tính trong ví dụ | Script tìm mọi biểu thức dạng `a × b + c = d` trong cả ba repo và tính lại; xem tay các ví dụ không viết dưới dạng đó (sigmoid, FP4, băm XOR, sinkhorn, hadamard…) | Khớp |
| Link và số dòng code | Script kiểm tra mọi link tương đối, link chéo repo và số dòng `#L…` | Khớp |
| Mô tả kernel mHC | Đọc `hc_split_sinkhorn_kernel` trong `kernel.py` | Khớp (`pre` = σ + ε, `post` = 2σ, `comb` qua softmax + Sinkhorn 20 vòng) |

## 2. Đã sửa

| Trang | Vấn đề | Sửa |
|---|---|---|
| [vision-transformer.md](kien-thuc/vision-transformer.md) | Ghi ảnh 1344×1344 tạo 1058 token. Thực tế 1058 vượt giới hạn `vision_max_n_token = 1024`, nên code thu ảnh về 1302×1302, còn **994 token**. | Viết lại ví dụ theo đúng `image_processor.py` |
| [ced.md](kien-thuc/ced.md) | Công thức (1) của bài viết cho mọi lớp decoder, nhưng khi ghép với CSA2 chỉ lớp 20 thật sự tạo KV | Thêm lưu ý, nói rõ đây là cách đọc từ code |
| [bam-da-head.md](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/bam-da-head.md) (repo hoc-engram) | Ví dụ băm nhân m₀ với token **đầu** của cụm, trái với công thức của chính trang và với code gốc (m₀ đi với token **hiện tại**). Phát hiện khi viết bài tập chặng 10. | Tính lại: mix = 93, chỉ số [2, 8, 17] |
| [hoc-tang-cuong.md](kien-thuc/hoc-tang-cuong.md) | Công thức GRPO lược bỏ số hạng phạt KL mà không nói | Thêm ghi chú |

Các lần sửa trước đó, trong quá trình viết: số dòng code của `kernel.py`, indexer (L536 → L544), `compute_hash_multipliers` (L63 → L64); ví dụ số ở trang Sinkhorn, Lấy mẫu, Hadamard.

Ngoài ra, mọi **lời giải mẫu** trong [bai-tap/](bai-tap/README.md) đều đã được chạy và đạt 100% bộ chấm. Nhiều bài chấm bằng chính các ví dụ số trong trang kiến thức, nên đây cũng là một lớp kiểm tra nữa cho các ví dụ đó.

## 3. Giới hạn

- **Không độc lập.** Người viết tự kiểm tra bài của mình, nên một cách hiểu sai có từ đầu có thể vẫn lọt qua.
- **Code chưa được chạy.** Môi trường thẩm định không cài được PyTorch. Bảng "công thức ↔ dòng code" được kiểm tra bằng cách đọc code.
- **Phần kiến thức nền** (vector, attention, optimizer…) là kiến thức phổ thông. Phần này được kiểm tra phép tính và công thức, chưa được đối chiếu với từng giáo trình.
- **Chỗ bài báo không nói rõ** (ví dụ cách CED và CSA2 ghép với nhau, hay giới hạn số token ảnh) được suy ra từ code và có ghi chú rõ ở trang tương ứng.

Nếu bạn thấy chỗ nào sai, hãy ghi lại trang, câu, và lý do (kèm nguồn nếu có).
