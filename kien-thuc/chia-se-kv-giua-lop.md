# Chia sẻ KV giữa các lớp (cross-layer KV sharing)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 50/81** · Chặng 8: Attention nén của V4.1 · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [CSA2](csa2.md) · Bài tiếp: [Hierarchical sparse indexer](hierarchical-sparse-indexer.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Thay vì mỗi lớp attention có một KV cache riêng, để một nhóm lớp dùng chung cache của một lớp; bộ nhớ KV giảm tỉ lệ với kích thước nhóm. Đây là "chiều lớp" trong ba chiều giảm KV.

**Cần biết trước:** [KV cache](kv-cache.md) · [Attention](attention.md)
**Áp dụng trong V4.1:** [CSA2](csa2.md) · [CED](ced.md)

---

## 1. Các hướng tiếp cận trước

| Phương pháp | Dùng chung cái gì | Ghi chú |
|---|---|---|
| **CLA** (Cross-Layer Attention, Brandon và cộng sự 2024) | KV giữa các lớp kề nhau | Giảm KV thêm 2 lần so với MQA |
| **YOCO** (You Only Cache Once, Sun và cộng sự 2024) | Nửa trên dùng KV do nửa dưới tạo ra | Prefill chỉ cần nửa dưới → cảm hứng cho [CED](ced.md) |
| **IndexCache** (2026) | Chỉ số top-k của attention thưa | Giảm tính indexer, **không** giảm KV |
| **YOIO** (You Only Index Once, 2026) | Một lần định tuyến thưa cho cả mạng | Theo bài báo V4.1: hạn chế chất lượng |
| **HySparse** (2026) | Lớp thưa dùng KV của lớp dày | Vẫn giữ các lớp attention đầy đủ |

## 2. Cách DeepSeek-V4.1 làm

[CSA2](csa2.md) **tách rời** hai thứ được chia sẻ:

- **Cache** (KV chính + indexer K): chia sẻ trong nhóm, do lớp Full tạo.
- **Lựa chọn** (top-k): có thể chia sẻ (Reuse) hoặc làm lại (Reindex).

Thêm vào đó, mỗi lớp vẫn có **Query riêng** và **SWA KV riêng**, nên dù dùng chung "trí nhớ xa", mỗi lớp vẫn hỏi theo cách riêng và nhìn ngữ cảnh gần theo trạng thái của chính mình.

## 3. Vì sao không làm mất khả năng của mô hình

Trực giác: các lớp liền nhau thường có KV rất giống nhau, nên nhiều bản sao là thừa. Điều quan trọng là mỗi lớp vẫn **truy vấn** khác nhau. Bài báo cho thấy V4.1 dù KV nhỏ hơn 4 lần vẫn mạnh hơn V4-Flash (Bảng 1).

## Xem thêm

- [CSA2](csa2.md) · [CED](ced.md) · [KV cache](kv-cache.md)

## Nguồn

- Brandon và cộng sự (2024), *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention*: https://arxiv.org/abs/2405.12981
- Sun và cộng sự (2024), *You Only Cache Once: Decoder-Decoder Architectures for Language Models*: https://arxiv.org/abs/2405.05254
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.3.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (51/81): [Hierarchical sparse indexer](hierarchical-sparse-indexer.md)

⬅️ Bài trước: [CSA2](csa2.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
