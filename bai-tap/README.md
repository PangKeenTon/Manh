# Bài tập code theo lộ trình

> **Tóm tắt một câu:** 13 file Python ứng với 13 chặng của [lộ trình đọc](../LO_TRINH_DOC.md), tổng cộng **71 bài**. Mỗi bài là một hàm bạn tự viết, có **bộ chấm tự động** báo ✅/❌ kèm gợi ý, và có **lời giải mẫu** để đối chiếu.

Chỉ cần **Python 3.9+** và **NumPy**, chạy được trên máy tính thường, không cần GPU hay PyTorch.

## Cách dùng

```bash
# 1. Tải repo về máy (hoặc tải file ZIP từ GitHub)
git clone https://github.com/PangKeenTon/Manh.git
cd Manh/bai-tap

# 2. Cài NumPy (một lần)
pip install numpy

# 3. Mở file của chặng bạn vừa đọc xong, điền code vào chỗ `raise NotImplementedError`, rồi chạy:
python chang_01_toan_nen.py
```

Kết quả trông như sau:

```
=== Chặng 1 · Toán nền ===
✅ Bài 1: tích vô hướng
❌ Bài 2: độ giống cosine: hai vector cùng hướng thì cosine = 1
⏳ Bài 3: nhân ma trận với vector: chưa làm
...
--- Đạt 1/5 bài ---
```

Bí quá thì xem `loi-giai/` (chạy `python loi-giai/chang_01_toan_nen.py` sẽ thấy lời giải đạt 100%). Nhưng hãy cố tự làm trước: viết sai rồi sửa mới là lúc hiểu bài.

**Không có Python trên máy?** Mở [Google Colab](https://colab.research.google.com), tạo notebook, tải file `_kiemtra.py` và file bài tập lên, rồi chạy `!python chang_01_toan_nen.py` trong một ô.

## Danh sách

| Chặng | File | Bài | Bạn sẽ tự viết |
|---|---|---|---|
| 1 | [chang_01_toan_nen.py](chang_01_toan_nen.py) | 5 | tích vô hướng, cosine, nhân ma trận, softmax ổn định, ReLU/SiLU |
| 2 | [chang_02_mang_no_ron.py](chang_02_mang_no_ron.py) | 6 | đếm tham số, lan truyền xuôi, cross-entropy, gradient descent, Adam, **lan truyền ngược** |
| 3 | [chang_03_mo_hinh_ngon_ngu.py](chang_03_mo_hinh_ngon_ngu.py) | 6 | một bước BPE, embedding = one-hot, mô hình bigram, temperature, top-p, sinh văn bản |
| 4 | [chang_04_transformer.py](chang_04_transformer.py) | 6 | attention nhân quả, multi-head, RMSNorm, SwiGLU, RoPE, **một khối Transformer** |
| 5 | [chang_05_chay_mo_hinh.py](chang_05_chay_mo_hinh.py) | 6 | kích thước KV cache, decode với cache, **online softmax (FlashAttention)**, INT8, FP4, xác minh token nháp |
| 6 | [chang_06_moe.py](chang_06_moe.py) | 5 | sqrtsoftplus, bộ định tuyến bias, lớp MoE, cân bằng tải, định tuyến theo nhóm |
| 7 | [chang_07_dsa_v32.py](chang_07_dsa_v32.py) | 6 | điểm lightning indexer, top-k nhân quả, attention thưa, Hadamard, KL, mục tiêu của indexer |
| 8 | [chang_08_attention_v41.py](chang_08_attention_v41.py) | 6 | bộ nén KV, cửa sổ trượt, ứng viên theo khối, attention CSA2, **890 byte/token**, chi phí indexer |
| 9 | [chang_09_mhc.py](chang_09_mhc.py) | 5 | Sinkhorn, một bước mHC, vì sao cần ngẫu nhiên kép, Newton–Schulz (Muon), chỉnh RMS |
| 10 | [chang_10_engram.py](chang_10_engram.py) | 6 | nén tokenizer, n-gram, băm nhân-XOR, số nguyên tố cho head, cổng ngữ cảnh, tra bảng |
| 11 | [chang_11_dspark_vit.py](chang_11_dspark_vit.py) | 5 | xác suất sống sót, chọn số token kiểm tra, số token ảnh, cắt ô, pixel-unshuffle |
| 12 | [chang_12_huan_luyen.py](chang_12_huan_luyen.py) | 5 | mất mát SFT, lợi thế GRPO, mục tiêu cắt, chưng cất, phạt độ dài |
| 13 | [chang_13_tong_hop.py](chang_13_tong_hop.py) | 4 | tham số kích hoạt, KV 1 triệu token, **một "DeepSeek tí hon" chạy được**, sinh văn bản |

Các bài in đậm khó hơn, có thể để lại làm sau.

## Ghi chú

- Phần cuối mỗi file ("Phần kiểm tra") chấm bài bằng các tính chất phải đúng: kết quả khớp ví dụ trong trang kiến thức, attention phải nhân quả, gradient khớp đạo hàm số… Bạn không cần sửa phần này.
- Bài tập mô phỏng **ý tưởng** của code DeepSeek ở dạng NumPy thu nhỏ. Nhiều bài bám sát từng dòng code gốc (bộ nén KV, bộ định tuyến, băm Engram, cổng ngữ cảnh, đếm token ảnh), nhưng đây không phải code chạy được mô hình thật.
- Mọi lời giải mẫu đều đã được chạy và đạt 100% bộ chấm.
