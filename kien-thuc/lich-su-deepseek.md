# Lịch sử các mô hình DeepSeek

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 81/81** · Chặng 13: Tổng hợp DeepSeek-V4.1 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Bài giải thích V4.1](../GIAI_THICH_DeepSeek_V4.1_Flash.md) · 🎉 Đây là bài cuối cùng
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Từ 2023 đến 2026, DeepSeek liên tục cải tiến theo một hướng: **giữ chất lượng cao nhưng giảm chi phí**, qua MoE, MLA, huấn luyện FP8, RL cho suy luận, attention thưa và cuối cùng là chia sẻ KV giữa các lớp. Mỗi đời mượn ý tưởng của đời trước.

**Liên quan:** [DeepSeek-V4.1 tổng quan](deepseek-v41.md)

---

## 1. Dòng thời gian

| Thời điểm | Mô hình | Đóng góp chính | Trang liên quan |
|---|---|---|---|
| 11/2023 | DeepSeek LLM (7B, 67B) | Mô hình dày, nghiên cứu luật mở rộng | [Tiền huấn luyện](tien-huan-luyen.md) |
| 01/2024 | **DeepSeekMoE** | Chuyên gia nhỏ và nhiều + chuyên gia chung | [MoE](moe.md) |
| 02/2024 | DeepSeekMath | **GRPO** | [Học tăng cường](hoc-tang-cuong.md) |
| 05/2024 | **DeepSeek-V2** (236B/21B) | **MLA**: KV nén thành latent | [MHA/GQA/MLA](mha-gqa-mla.md) |
| 12/2024 | **DeepSeek-V3** (671B/37B) | Cân bằng tải không cần loss phụ, MTP, huấn luyện **FP8** | [Cân bằng tải](can-bang-tai.md) · [Lượng tử hoá](luong-tu-hoa.md) |
| 01/2025 | **DeepSeek-R1** | RL thuần làm nảy sinh suy luận dài (`<think>`) | [Học tăng cường](hoc-tang-cuong.md) |
| 09–12/2025 | **DeepSeek-V3.2** | **DSA**: attention thưa với lightning indexer | [Sparse attention](sparse-attention.md) · [Indexer](indexer.md) |
| 12/2025 | mHC (bài nghiên cứu) | Hyper-connection ràng buộc bằng Sinkhorn | [mHC](mhc.md) |
| 01/2026 | Engram (bài nghiên cứu) | Bộ nhớ tra cứu n-gram | [Engram](engram.md) |
| 2026 | **DeepSeek-V4** (Flash 284B/13B, Pro 1,6T/49B) | Ngữ cảnh 1M: CSA + HCA, mHC, Muon, KV indexer FP4 | [Nén KV](nen-kv.md) · [Muon](muon.md) |
| 2026 | DSpark (bài nghiên cứu) | Giải mã suy đoán lập lịch theo độ tự tin | [DSpark](dspark.md) |
| 2026 | **DeepSeek-V4.1-Flash** (552B + 196B Engram; 8B/16B) | CED, CSA2, Single-Pass mHC, Engram, DSpark, KV FP4, đa phương thức gốc | [DeepSeek-V4.1](deepseek-v41.md) |

(Thời điểm theo ngày đăng arXiv của các bài báo được dẫn; một số mốc 2026 chỉ ghi năm.)

## 2. Cùng một sợi chỉ: KV cache ngày càng nhỏ

| Đời | Cách giảm KV | Ước tính byte/token |
|---|---|---|
| DeepSeek LLM 67B | GQA (8 KV head), BF16 | ~389.000 |
| V2/V3 | MLA (latent 512 + RoPE 64) | ~70.000 (V3, 61 lớp, BF16) |
| V4 | + nén chuỗi (CSA/HCA), FP8 | vài nghìn |
| **V4.1** | + chia sẻ giữa lớp, CED, FP4 | **890** |

Tức là khoảng **437 lần** nhỏ hơn so với DeepSeek LLM 67B. Cách tính chi tiết ở [KV cache](kv-cache.md).

## 3. Cùng một sợi chỉ: "thưa" ở mọi nơi

- **Thưa về tham số:** [MoE](moe.md), mỗi token dùng vài phần trăm chuyên gia.
- **Thưa về attention:** [Sparse attention](sparse-attention.md), mỗi query nhìn 640 mục.
- **Thưa về bộ nhớ:** [Engram](engram.md), mỗi token tra 24 dòng trong 768 triệu dòng.
- **Thưa về lớp:** [CED](ced.md), prefill chỉ chạy nửa mô hình.

## Nguồn

- DeepSeek LLM: https://arxiv.org/abs/2401.02954
- DeepSeekMoE: https://arxiv.org/abs/2401.06066
- DeepSeekMath: https://arxiv.org/abs/2402.03300
- DeepSeek-V2: https://arxiv.org/abs/2405.04434
- DeepSeek-V3: https://arxiv.org/abs/2412.19437
- DeepSeek-R1: https://arxiv.org/abs/2501.12948
- DeepSeek-V3.2: https://arxiv.org/abs/2512.02556
- mHC: https://arxiv.org/abs/2512.24880 · Engram: arXiv:2601.07372 · DeepSeek-V4: arXiv:2606.19348 · DSpark: arXiv:2607.05147

<!-- lo-trinh:bottom:start -->
---

### 🎉 Bạn đã đọc hết lộ trình!

Hãy làm [bài tập tổng kết](../LO_TRINH_DOC.md#chặng-13--tổng-hợp-deepseek-v41) rồi thử đọc bài báo gốc.

⬅️ Bài trước: [Bài giải thích V4.1](../GIAI_THICH_DeepSeek_V4.1_Flash.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
