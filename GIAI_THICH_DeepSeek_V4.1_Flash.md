# Giải thích DeepSeek-V4.1-Flash cho người mới học AI

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 80/81** · Chặng 13: Tổng hợp DeepSeek-V4.1 · [🗺️ Mục lục](LO_TRINH_DOC.md)  
⬅️ Bài trước: [DeepSeek-V4.1 tổng quan](kien-thuc/deepseek-v41.md) · Bài tiếp: [Lịch sử DeepSeek](kien-thuc/lich-su-deepseek.md) ➡️
<!-- lo-trinh:top:end -->

> **Bài báo:** *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression* (DeepSeek-AI, 51 trang)
> **Nguồn:** https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
> **Đã tải về thư mục:** [`DeepSeek-V4.1-Flash/`](DeepSeek-V4.1-Flash/)
>
> - Bài báo PDF: [`DeepSeek_V41_Tech_Report.pdf`](DeepSeek-V4.1-Flash/DeepSeek_V41_Tech_Report.pdf)
> - Code suy luận (inference) công khai: [`inference/`](DeepSeek-V4.1-Flash/inference/)
> - Code định dạng hội thoại: [`encoding/`](DeepSeek-V4.1-Flash/encoding/)
> - File cấu hình mô hình thật: [`inference/config.json`](DeepSeek-V4.1-Flash/inference/config.json)
>
> (Không tải trọng số mô hình `*.safetensors` vì chúng nặng hàng trăm GB.)

---

## Mục lục

0. [Kiến thức nền cần có (đọc nhanh)](#0-kiến-thức-nền-cần-có)
1. [Ý chính của bài báo](#1-ý-chính-của-bài-báo)
2. [Kiến trúc mô hình](#2-kiến-trúc-mô-hình)
3. [Các file code chính](#3-các-file-code-chính)
4. [Công thức trong bài ↔ đoạn code tương ứng](#4-công-thức-trong-bài--đoạn-code-tương-ứng)
5. [Những phần trong bài KHÔNG có trong code](#5-những-phần-trong-bài-không-có-trong-code)
6. [Gợi ý thứ tự đọc code](#6-gợi-ý-thứ-tự-đọc-code)

---

## 0. Kiến thức nền cần có

Nếu bạn mới học, hãy nắm vài khái niệm sau trước khi đọc tiếp:

| Thuật ngữ | Giải thích ngắn |
|---|---|
| **Token** | Một "mảnh" văn bản (một từ, một phần của từ, hoặc một ô ảnh). Mô hình xử lý chuỗi token. |
| **Transformer / layer (lớp)** | Mô hình gồm nhiều lớp xếp chồng. Mỗi lớp có 2 phần: **Attention** (cho token "nhìn" các token khác) và **FFN** (tính toán riêng trên từng token). |
| **Attention, Q/K/V** | Mỗi token tạo ra một *Query* (Q, "tôi đang tìm gì"), một *Key* (K, "tôi chứa gì") và một *Value* (V, "nội dung của tôi"). Điểm số = Q·K, rồi softmax, rồi lấy trung bình có trọng số của V. |
| **KV cache** | Khi sinh văn bản từng token một, mô hình **lưu lại K và V** của các token cũ để khỏi tính lại. Bộ nhớ này tăng theo độ dài ngữ cảnh — với 1 triệu token, nó cực lớn. **Đây là thứ bài báo muốn thu nhỏ.** |
| **Prefill / Decode** | *Prefill*: đọc toàn bộ prompt đầu vào một lần (tốn tính toán). *Decode*: sinh từng token đầu ra (tốn đọc bộ nhớ KV cache). |
| **MoE (Mixture-of-Experts)** | Thay vì 1 FFN lớn, có nhiều "chuyên gia" (expert) nhỏ; mỗi token chỉ đi qua vài expert được một "bộ định tuyến" (gate/router) chọn. Nhờ vậy mô hình có rất nhiều tham số nhưng mỗi token chỉ "kích hoạt" một phần nhỏ. |
| **Sparse attention (attention thưa)** | Thay vì nhìn **tất cả** token cũ, mỗi query chỉ nhìn **top-k** token quan trọng nhất (do một bộ "indexer" chấm điểm và chọn ra). |
| **SWA (Sliding Window Attention)** | Mỗi token chỉ nhìn `n_win` token gần nhất (ở đây `n_win = 128`). |
| **RMSNorm, RoPE** | RMSNorm: chuẩn hoá vector về độ lớn ổn định. RoPE: cách mã hoá vị trí bằng cách "xoay" vector Q/K theo vị trí. |
| **FP8 / FP4** | Số thực 8 bit / 4 bit (thay cho 16/32 bit) → tốn ít bộ nhớ hơn, đổi lại kém chính xác hơn một chút. |

---

## 1. Ý chính của bài báo

### 1.1. Vấn đề

Ngày nay mô hình ngôn ngữ thường được dùng làm **agent** (tác tử): tự gọi công cụ, đọc file, chạy lệnh... qua hàng trăm lượt. Ngữ cảnh vì thế rất dài (tới 1 triệu token) và phần lớn là **đầu vào** (input-heavy). Hai chi phí lớn nhất là:

1. **Tính toán prefill** — mỗi lần gọi tool xong, mô hình lại phải đọc thêm một đoạn input dài.
2. **Bộ nhớ KV cache** — chiếm bộ nhớ GPU (HBM), ổ SSD (khi lưu lại để dùng tiếp) và băng thông truyền dữ liệu.

### 1.2. Giải pháp — 3 tầng tối ưu

| Tầng | Kỹ thuật | Tác dụng |
|---|---|---|
| **Kiến trúc** | **CED** (Causal Encoder-Decoder) | Nửa trên của mô hình lấy KV từ nửa dưới → prefill chỉ cần chạy ~nửa mô hình (8B tham số kích hoạt khi prefill, 16B khi decode). |
| **Kiến trúc** | **CSA2** (Compressed Sparse Attention 2) | Nén KV theo chiều chuỗi (2 token → 1 mục), và **dùng chung KV giữa nhiều lớp** (chế độ Full / Reindex / Reuse). |
| **Độ chính xác** | **FP4 main KV cache** | Lưu KV bằng số 4 bit thay vì 8 bit → giảm gần một nửa. |
| **Triển khai** | **SWA Bounded Replay** | Không lưu KV của cửa sổ trượt (SWA) xuống SSD nữa; khi cần thì chỉ tính lại 128 token cuối. |

### 1.3. Kết quả chính (theo bài báo)

- Tổng tham số "xương sống" (backbone): **552B**, cộng **196B** tham số Engram. Kích hoạt **8B/token khi prefill**, **16B/token khi decode**.
- KV cache toàn cục: **890 byte/token** — khoảng **1/4** so với DeepSeek-V4-Flash và **1/437** so với DeepSeek-V1.
- KV cache lưu bền (trên SSD/RAM): khoảng **1/8** so với V4-Flash.
- Kéo dài ngữ cảnh từ 4K lên 1M (gấp 256 lần) mà FLOPs mỗi token decode chỉ tăng ~1/4.
- Tiền huấn luyện trên **45T token** đa phương thức (văn bản + ảnh). Bản Base ngang V4-Pro-Base dù chỉ có 1/3 tổng tham số.
- Hậu huấn luyện (SFT → RL → on-policy distillation) **không có thuật toán mới**; mọi cải tiến nằm ở dữ liệu và môi trường agent.

> 💡 **Kiểm chứng con số 890 byte bằng config** (bài tập hay cho người mới):
> Mỗi mục main KV có 512 kênh × 4 bit = 256 byte + 512/16 = 32 byte hệ số scale (E4M3) = **288 byte**.
> Mỗi mục indexer K có 128 kênh × 4 bit = 64 byte + 128/32 = 4 byte scale = **68 byte**.
> - Encoder: 3 lớp Full (nén tỉ lệ 2 → mỗi token chiếm 1/2 mục): 3 × (288 + 68) / 2 = **534**
> - Decoder: 1 lớp Full (tỉ lệ 1): 288 + 68 = **356**
> - Tổng: 534 + 356 = **890 byte/token** ✅ — khớp đúng với con số trong Abstract.
>
> Các lớp ở chế độ Reindex/Reuse **không lưu KV riêng** — đó là lý do tiết kiệm được.

---

## 2. Kiến trúc mô hình

### 2.1. Bức tranh tổng thể (Hình 3 trong bài)

```
                 ┌──────────── Ảnh ───────────┐
                 │  DeepSeek-ViT (32 lớp)     │
                 │  + pixel-unshuffle 3×3     │
                 │  + MLP projector (Aligner) │
                 └─────────────┬──────────────┘
Văn bản → Embedding ───────────┴──► chuỗi embedding (text + ảnh xen kẽ)
                                         │  nhân thành 4 bản sao (mHC)
                                         ▼
   ┌────────────────────────── CAUSAL ENCODER (lớp 0–19) ─────────────────────────┐
   │ Lớp 0–1 : chỉ SWA                     (Engram ở lớp 1)                        │
   │ Lớp 2–19: CSA2 nén tỉ lệ 2, chia 3 nhóm × 6 lớp:                               │
   │           [Full, Reuse, Reuse, Reuse, Reuse, Reuse]   (Engram ở lớp 14)        │
   └──────────────────────────────────┬────────────────────────────────────────────┘
                                      │ H_{L/2}  (trạng thái ẩn cuối encoder)
                                      ▼  → chiếu thành global KV cho decoder
   ┌──────────────────────────── DECODER (lớp 20–39) ──────────────────────────────┐
   │ CSA2 tỉ lệ 1 (không nén), 5 nhóm × 4 lớp:                                       │
   │   nhóm 1: [Full,    Reuse, Reuse, Reuse]   ← lớp 20 tạo "candidate pool"        │
   │   nhóm 2–5: [Reindex, Reuse, Reuse, Reuse]  ← chỉ chấm điểm trong pool         │
   └──────────────────────────────────┬────────────────────────────────────────────┘
                                      ▼
                          Đầu ra (logits) ──► token tiếp theo
                          DSpark (3 khối nhỏ) ──► nháp 5 token cho speculative decoding
```

**Mọi lớp** đều dùng **MoE** cho phần FFN: 1 expert dùng chung + 384 expert định tuyến, mỗi token chọn 6.

Các thông số chính (bài báo mục 4.2.1, khớp với `inference/config.json`):

| Thông số | Giá trị | Tên trong `config.json` |
|---|---|---|
| Số lớp | 40 (20 encoder + 20 decoder) | `n_layers: 40` |
| Chiều ẩn `d` | 5120 | `dim` |
| Số head attention / chiều head | 64 / 512 | `n_heads`, `head_dim` |
| Chiều nén Q | 1280 | `q_lora_rank` |
| Cửa sổ SWA `n_win` | 128 | `window_size` |
| Top-k của sparse attention | 512 | `index_topk` |
| Indexer: số head / chiều head | 32 / 128 | `index_n_heads`, `index_head_dim` |
| Candidate pool | 2048 khối × 8 vị trí = 16.384 | `candidate_topk_blocks`, `candidate_block_size` |
| Tỉ lệ nén theo lớp | `[0,0, 2×18, 1×20, 0,0,0]` | `compress_ratios` (3 số 0 cuối là của DSpark) |
| Lớp Full (sinh KV) | 2, 8, 14, 20 | `kv_source_layers` |
| Lớp có indexer (Full + Reindex) | 2, 8, 14, 20, 24, 28, 32, 36 | `index_source_layers` |
| MoE | 1 shared + 384 routed, chọn 6, chiều 2304 | `n_shared_experts`, `n_routed_experts`, `n_activated_experts`, `moe_inter_dim` |
| mHC | 4 luồng residual, 20 vòng Sinkhorn | `hc_mult`, `hc_sinkhorn_iters` |
| Engram | lớp 1 và 14, n-gram 2–4, 8 head | `engram_layer_ids`, `engram_max_ngram_size`, `engram_n_heads` |

### 2.2. Causal Encoder-Decoder (CED) — mục 2.2

**Ý tưởng:** Trong Transformer thường, lớp nào cũng tự tạo K,V từ trạng thái ẩn của chính nó → phải chạy **hết 40 lớp** cho mọi token của prompt. CED (lấy cảm hứng từ YoCo) chia đôi:

- **Encoder** (20 lớp dưới): chạy bình thường.
- **Decoder** (20 lớp trên): global KV **không** lấy từ trạng thái ẩn của chính lớp đó, mà **chiếu thẳng từ đầu ra của encoder** `H_{L/2}`.

→ Khi prefill một prompt dài, chỉ cần chạy encoder là đã có đủ KV cho cả decoder. Chi phí prefill giảm từ `O(N·L)` xuống khoảng `O(N·L/2)` — **gần một nửa**.

Riêng SWA (cửa sổ cục bộ) thì mỗi lớp decoder vẫn tự tính từ trạng thái của nó. Để khỏi phải chạy decoder trên cả prompt, bài báo dùng **Decoder SWA Bounded Replay**: chỉ chạy decoder trên **128 token cuối** của prompt (xấp xỉ, nhưng thực nghiệm cho thấy gần như không giảm chất lượng).

### 2.3. Compressed Sparse Attention 2 (CSA2) — mục 2.3

Bài báo nói có **3 chiều** để giảm KV cache, nhân với nhau:

1. **Kích thước mỗi mục** — ví dụ MLA của DeepSeek: mọi head dùng chung 1 vector "latent" (ở đây 512 chiều).
2. **Chiều chuỗi** — gộp `m` token thành 1 mục (ở encoder `m = 2`).
3. **Chiều lớp** — nhiều lớp **dùng chung** một KV cache. ← **cái mới của CSA2**.

Mỗi lớp attention của CSA2 nhìn vào 2 nguồn cùng lúc:
- **SWA KV**: 128 token gần nhất (lớp nào cũng tự tính).
- **Main KV đã nén**: chỉ lấy **top-512** mục do **indexer** chọn.

**Ba chế độ** (Hình 4):

| Chế độ | Main KV + Indexer K | Top-K indices | Ghi chú |
|---|---|---|---|
| **Full** | Tự tính | Tự tính (chạy indexer) | Giống 1 lớp CSA đầy đủ của V4 |
| **Reindex** | Dùng lại của lớp Full gần nhất | **Tự tính lại** bằng indexer Q của mình | Chọn lại vị trí khác, nhưng không lưu KV mới |
| **Reuse** | Dùng lại | Dùng lại của lớp Full/Reindex gần nhất | Rẻ nhất: chỉ tính Q và SWA KV |

So với CSA cũ (V4), CSA2 còn **đơn giản hoá**: bỏ phần nén chồng lấn (overlap) và bỏ embedding vị trí tuyệt đối khi nén; **indexer K được chiếu từ main KV** thay vì có đường nén riêng.

### 2.4. Hierarchical Sparse Indexer — mục 2.3.2

Ngay cả khi tái sử dụng, các lớp Reindex vẫn phải chấm điểm **toàn bộ** ngữ cảnh (tới 1 triệu vị trí). Giải pháp 2 cấp (Hình 5):

1. **Cấp 1** (lớp 20, Full): chấm điểm mọi vị trí, chia thành khối 8 vị trí, điểm của khối = **max** điểm trong khối, chọn **2048 khối** tốt nhất → "candidate pool" 16.384 vị trí.
2. **Cấp 2** (lớp 24, 28, 32, 36 — Reindex): chỉ chấm điểm **trong pool**, rồi chọn top-512 của riêng mình.

→ Chi phí của các indexer sau **không còn tăng theo độ dài ngữ cảnh**.

### 2.5. Các phần mở rộng — mục 2.4

- **Single-Pass mHC**: mHC giữ **4 bản sao** của luồng residual thay vì 1, và học cách trộn chúng. "Single-pass" là một mẹo dời hệ số trộn đi một khối để có thể gộp thành **một kernel GPU duy nhất** → giảm một nửa lưu lượng bộ nhớ.
- **Engram**: "bộ nhớ có điều kiện" — tra bảng băm theo **n-gram** (cụm 2, 3, 4 token liền nhau) để lấy vector ghi nhớ, rồi cộng vào luồng residual qua một cổng (gate). Giống một cuốn từ điển khổng lồ (196B tham số) mà mô hình tra cứu rất rẻ.
- **DSpark**: bộ "đoán nháp" cho *speculative decoding* — 3 khối Transformer nhỏ đoán trước 5 token, mô hình chính kiểm tra lại. Có *Markov head* (mô hình hoá phụ thuộc giữa các token nháp) và *confidence head* (dự đoán xác suất được chấp nhận).
- **FP4 Main KV Cache**: lưu main KV dạng E2M1 (4 bit), cứ 16 kênh có 1 hệ số scale E4M3. Lượng tử hoá **sau** khi áp RoPE. SWA KV vẫn để FP8 vì nhạy cảm hơn.

### 2.6. Tối ưu hoá huấn luyện — mục 2.5

- **Muon theo từng head** cho trọng số Q, K.
- **Momentum + Sinkhorn balancing** (Thuật toán 1) cho bảng Engram, embedding và đầu ra — tiết kiệm bộ nhớ hơn Adam.
- **Cân bằng tải MoE theo phương thức**: token ảnh và token văn bản có **bias định tuyến riêng**.

---

## 3. Các file code chính

Code trong `inference/` là **bản tham khảo dễ đọc** (theo README của nó: *"A readable reference implementation rather than a production serving engine"*), không phải engine chạy thật của DeepSeek. Nó dùng PyTorch + [TileLang](https://github.com/tile-ai/tilelang) cho kernel GPU.

| File | Dòng | Vai trò |
|---|---|---|
| [`inference/model.py`](DeepSeek-V4.1-Flash/inference/model.py) | 1312 | **File quan trọng nhất.** Toàn bộ mô hình: Attention/CSA2, Compressor, Indexer, MoE, mHC (Block), Engram, DSpark, Transformer. |
| [`inference/kernel.py`](DeepSeek-V4.1-Flash/inference/kernel.py) | 591 | Kernel GPU viết bằng TileLang: lượng tử hoá FP8/FP4, nhân ma trận FP8/FP4, **sparse attention**, **Sinkhorn của mHC**. |
| [`inference/engram.py`](DeepSeek-V4.1-Flash/inference/engram.py) | 184 | Tính **mã băm n-gram** cho Engram (nén tokenizer, chọn số nguyên tố, phép XOR). |
| [`inference/vision.py`](DeepSeek-V4.1-Flash/inference/vision.py) | 119 | **DeepSeek-ViT** (bộ mã hoá ảnh) + **Aligner** (pixel-unshuffle 3×3 + MLP). |
| [`inference/image_processor.py`](DeepSeek-V4.1-Flash/inference/image_processor.py) | 173 | Đọc ảnh, đổi kích thước, cắt patch, tạo các token ảnh. |
| [`inference/generate.py`](DeepSeek-V4.1-Flash/inference/generate.py) | 218 | Vòng lặp sinh văn bản: prefill 1 lần, rồi decode từng token. |
| [`inference/convert.py`](DeepSeek-V4.1-Flash/inference/convert.py) | 205 | Chuyển checkpoint Hugging Face thành các file chia theo GPU (tensor-parallel). |
| [`inference/config.json`](DeepSeek-V4.1-Flash/inference/config.json) | — | Siêu tham số của mô hình thật. |
| [`encoding/encoding.py`](DeepSeek-V4.1-Flash/encoding/encoding.py) | — | Định dạng hội thoại (chat template) thành chuỗi token. |

### Bản đồ các lớp (class) trong `model.py`

```
Transformer                         (dòng 1186) – mô hình hoàn chỉnh
├── ParallelEmbedding               (152)  – embedding token
├── ViT + Aligner                   (vision.py) – nhánh ảnh
├── NgramHashState                  (engram.py) – mã băm cho Engram
├── Block × 40                      (909)  – một lớp Transformer với mHC
│   ├── Engram (chỉ lớp 1 và 14)    (328)
│   ├── Attention                   (614)  – CSA2 = SWA + KV nén
│   │   ├── Compressor              (429)  – nén m token → 1 mục KV
│   │   └── Indexer                 (488)  – chấm điểm, chọn top-k
│   │       └── select_candidate_blocks (584) – cấp 1 của indexer phân cấp
│   └── MoE                         (856)
│       ├── Gate                    (794)  – bộ định tuyến
│       └── Expert                  (832)  – SwiGLU FFN
├── ParallelHead                    (999)  – lớp đầu ra (logits)
└── DSparkBlock × 3                 (1103) – bộ nháp speculative decoding
SharedAttentionRuntime              (1169) – "hộp thư" để các lớp chia sẻ KV / indices
```

### Luồng chạy khi gọi `Transformer.forward` ([model.py:1245](DeepSeek-V4.1-Flash/inference/model.py#L1245))

1. `engram_hash(...)` — tính sẵn mã băm n-gram cho mọi vị trí.
2. `h = self.embed(input_ids)` — đổi token thành vector; nếu có ảnh thì `merge_image_embeddings` ghi đè vector ảnh vào đúng chỗ.
3. `h.unsqueeze(2).repeat(1, 1, hc_mult, 1)` — **nhân thành 4 bản sao** cho mHC.
4. Lặp qua 40 lớp: (nếu có) Engram → Block (attention + MoE).
5. `hc_pre` gộp 4 bản sao về 1 → `norm` → `head` → logits → `sample` chọn token.

---

## 4. Công thức trong bài ↔ đoạn code tương ứng

### 4.1. Công thức (1) — CED: decoder lấy KV từ encoder

**Bài báo:**
```
C_l = H_{L/2} · W_l^KV ,   Z_l = H_{L/2} · W_l^Z ,   l > L/2          (1)
```
`C` là mục KV, `Z` là trọng số nén tương ứng.

**Code:** Không có một hàm tên "CED"; nó được thể hiện qua **cấu hình chia sẻ KV**:

```json
"kv_source_layers": [2, 8, 14, 20]
```

Lớp **20** là lớp đầu tiên của decoder và là lớp Full duy nhất trong decoder. Đầu vào của nó chính là `H_{L/2}` (đầu ra của lớp 19 = lớp cuối encoder). Trong [`Attention._compress_kv`](DeepSeek-V4.1-Flash/inference/model.py#L740):

```python
if self.is_kv_source:                       # chỉ lớp 2, 8, 14, 20
    latent = self.compressor(x, start_pos)  # x ở lớp 20 = H_{L/2}  →  C = H_{L/2}·W^KV
    shared_attn.compress_kv = self.compress_kv_cache   # đăng lên "hộp thư" chung
...
return shared_attn.compress_kv[:bsz, :compress_len], idxs   # lớp 21–39 đọc lại từ đây
```

Phép nhân `H_{L/2}·W^KV` nằm trong [`Compressor.forward`](DeepSeek-V4.1-Flash/inference/model.py#L458): `self.wkv(x)`. Vì decoder có tỉ lệ nén `m = 1` nên nhánh `if ratio == 1: return self.norm(self.wkv(x))` được dùng — không cần `Z` (trọng số nén `wgate`) vì không có gì để gộp.

> ⚠️ Lưu ý: code tham khảo này vẫn **chạy cả 40 lớp** trên toàn bộ prompt (đơn giản, dễ đọc). Việc "chỉ chạy encoder khi prefill" + Decoder SWA Bounded Replay là tối ưu của hệ thống phục vụ thật, không có trong code công khai.

### 4.2. Nén chuỗi trong CSA2 (mục 2.3) — gộp `m` token thành 1

Bài báo mô tả bằng lời: mỗi mục main KV được tạo từ `m` token gốc, **không chồng lấn**, dùng trọng số nén `Z`. Viết thành công thức:

```
C_j = Σ_{i trong nhóm j}  softmax_i(Z_i) ⊙ (H_i · W^KV)          (nhóm = m token liên tiếp)
```

**Code** — [`Compressor.forward`](DeepSeek-V4.1-Flash/inference/model.py#L458), nhánh prefill:

```python
kv, score = self.wkv(x), self.wgate(x)        # H·W^KV  và  Z = H·W^Z
kv = kv.unflatten(1, (-1, ratio))             # chia thành các nhóm m token (không chồng lấn)
score = score.unflatten(1, (-1, ratio))
kv = (kv * score.softmax(dim=2)).sum(dim=2)   # trung bình có trọng số softmax trong nhóm
...
return self.norm(kv.to(dtype))                # RMSNorm
```

Khi decode (mỗi lần 1 token), token được nhét vào `kv_state`/`score_state`; khi đủ `m` token mới gộp (`should_compress = (start_pos + 1) % ratio == 0`).

### 4.3. Indexer của CSA2 — chấm điểm và chọn top-k

Bài báo: indexer dùng **indexer Q** và **indexer K** để chấm điểm main KV, chọn **top-512**; indexer K được **chiếu từ main KV**. Công thức (kế thừa từ DeepSeek-V3.2/V4):

```
score(t, s) = Σ_h  w_{t,h} · ReLU( q_{t,h} · k_s )
```

**Code** — [`Indexer.forward`](DeepSeek-V4.1-Flash/inference/model.py#L527):

```python
k = self.k_norm(self.wk(latent))       # indexer K = chiếu từ main KV latent  (điểm mới của CSA2)
...
q = self.wq_b(qr)...                   # indexer Q (dùng chung phần nén qr với main Q)
weights = self.weights_proj(x) * ...   # w_{t,h}
index_score = torch.einsum("bshd,btd->bsht", q, index_k)          # q·k
index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)   # Σ_h w·ReLU(q·k)
...
idxs = index_score.topk(topk, dim=-1, ...)                         # chọn top-512
```

Indexer Q và K được lượng tử hoá FP4 (`fp4_act_quant(q, fp4_block_size, True)`) như bài báo nói ở mục 2.4.4.

### 4.4. Ba chế độ Full / Reindex / Reuse (mục 2.3.1, Hình 4)

**Code:** chế độ của mỗi lớp được suy ra từ 2 danh sách trong config:

| Chế độ | Điều kiện trong code | Lớp |
|---|---|---|
| Full | `layer_id in kv_source_layers` (và cũng thuộc `index_source_layers`) | 2, 8, 14, 20 |
| Reindex | thuộc `index_source_layers` nhưng **không** thuộc `kv_source_layers` | 24, 28, 32, 36 |
| Reuse | không thuộc danh sách nào (nhưng `compress_ratio > 0`) | các lớp còn lại từ 3–39 |

Trong [`Attention.__init__`](DeepSeek-V4.1-Flash/inference/model.py#L654):

```python
self.is_kv_source    = is_backbone and layer_id in args.kv_source_layers     # có Compressor riêng?
self.is_index_source = is_backbone and layer_id in args.index_source_layers  # có Indexer riêng?
```

Sự chia sẻ đi qua đối tượng toàn cục [`SharedAttentionRuntime`](DeepSeek-V4.1-Flash/inference/model.py#L1169) (biến `shared_attn`) — giống một "hộp thư": lớp nguồn ghi vào, các lớp sau đọc ra.

```python
# model.py:723 – _compress_topk_idxs
if not self.is_index_source:
    return shared_attn.topk_idxs          # ← REUSE: dùng lại top-k của lớp trước
...
idxs = self.indexer(x, qr, latent, ...)   # ← FULL/REINDEX: tự chấm điểm
shared_attn.topk_idxs = idxs              # đăng lên cho các lớp Reuse phía sau
```

Còn trong [`Indexer.__init__`](DeepSeek-V4.1-Flash/inference/model.py#L500): `self.owns_k = layer_id in args.kv_source_layers` — chỉ lớp Full mới tạo indexer K; lớp Reindex đọc `shared_attn.index_k`.

### 4.5. Attention cuối cùng: SWA + KV đã chọn (Hình 4, khối "Core Attention")

Mỗi query attend vào **ghép** của SWA KV (128 token gần nhất) và các mục main KV được top-k chọn.

**Code** — [`Attention.forward`](DeepSeek-V4.1-Flash/inference/model.py#L766):

```python
qr = self.q_norm(self.wq_a(x))                    # nén Q xuống 1280 chiều (low-rank)
q  = self.wq_b(qr)...                             # bung ra 64 head × 512
kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)        # SWA KV + vị trí cửa sổ
if self.compress_ratio:
    compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.size(1))
    kv = torch.cat([kv, compress_kv], dim=1)                    # GHÉP 2 nguồn KV
    topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)   # GHÉP danh sách vị trí
o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
```

Lưu ý K và V **là cùng một vector** (`kv`, 512 chiều) — kiểu MLA của DeepSeek. Hàm `sparse_attn` ([kernel.py:311](DeepSeek-V4.1-Flash/inference/kernel.py#L311)) là softmax-attention kiểu FlashAttention, chỉ "gom" (gather) đúng các vị trí trong `topk_idxs`, cộng thêm một **attention sink** học được ở mẫu số:

```
o = Σ_s exp(q·k_s·scale) · v_s  /  ( Σ_s exp(q·k_s·scale) + exp(sink) )
```

(ứng với dòng `sum_exp[i] += T.exp(attn_sink[i] - scores_max[i])` trong kernel). Sink cho phép một head "không chú ý vào đâu cả" khi cần.

Đầu ra được chiếu qua `wo_a` (chia 8 nhóm, mỗi nhóm 1024 chiều = `o_groups`, `o_lora_rank` trong mục 4.2.1 của bài) rồi `wo_b`.

### 4.6. Hierarchical Sparse Indexer (mục 2.3.2, Hình 5)

**Bài báo:** điểm của khối = max điểm các vị trí trong khối; chọn 2048 khối × 8 vị trí; các lớp Reindex chỉ chấm trong pool.

**Code** — [`select_candidate_blocks`](DeepSeek-V4.1-Flash/inference/model.py#L584):

```python
scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)   # điểm khối = MAX trong khối 8 vị trí
scores = scores.masked_fill(... == last, torch.inf)            # luôn giữ khối mới nhất (chưa đầy)
top = scores.topk(min(topk_blocks, num_blocks), dim=-1)        # chọn 2048 khối
keep = ...scatter_(-1, top.indices, ...)
return keep.repeat_interleave(block_size, dim=-1)              # mặt nạ True/False cho từng vị trí
```

Và trong [`Indexer.forward`](DeepSeek-V4.1-Flash/inference/model.py#L570):

```python
if self.is_candidate_source:          # lớp 20: tạo pool
    shared_attn.candidates = select_candidate_blocks(index_score, ...)
elif self.uses_candidates:            # lớp 24, 28, 32, 36: chỉ chấm trong pool
    index_score = index_score.masked_fill(~shared_attn.candidates, -torch.inf)
```

> Ghi chú: code tham khảo vẫn tính điểm cho mọi vị trí rồi **che** (mask) bằng `-inf` — kết quả giống hệt, nhưng chưa tiết kiệm tính toán thật như kernel sản xuất.

### 4.7. Công thức (2) và (6) — mHC và Single-Pass mHC

**Bài báo:**
```
mHC gốc:       X_{l+1} = B_l·X_l + C_l·F_l( A_l·X_l ),       (A_l, B_l, C_l) = H(X_l)     (2)
Single-Pass:   X_{l+1} = B_l·X_l + C_l·F_l( A_{l-1}·X_l ),   (A_l, B_l, C_l) = H(X_l)     (6)
```
- `X_l` là 4 bản sao của luồng residual (`n = 4`, kích thước 4 × 5120).
- `A_l` (1×4): trộn 4 bản sao thành **1 đầu vào** cho khối `F_l` (attention hoặc MoE).
- `C_l` (4×1): phân phối đầu ra của `F_l` trở lại 4 bản sao.
- `B_l` (4×4): trộn các bản sao residual với nhau.
- **Khác biệt duy nhất của (6):** dùng `A_{l-1}` (hệ số của khối **trước**) thay vì `A_l`.

**Code** — [`Block`](DeepSeek-V4.1-Flash/inference/model.py#L909):

| Ký hiệu | Trong code | Chỗ |
|---|---|---|
| `H(X)` — dự đoán hệ số | `hc_mixes(...)` | [model.py:950](DeepSeek-V4.1-Flash/inference/model.py#L950) |
| `A` (pre) | `pre`/`pre_mix` = `sigmoid(...) + eps` | [kernel.py:427](DeepSeek-V4.1-Flash/inference/kernel.py#L427) |
| `C` (post) | `post` = `2 · sigmoid(...)` | [kernel.py:429](DeepSeek-V4.1-Flash/inference/kernel.py#L429) |
| `B` (comb) | `comb` — ma trận **ngẫu nhiên kép** (tổng hàng = tổng cột = 1) nhờ 20 vòng Sinkhorn | [kernel.py:431–460](DeepSeek-V4.1-Flash/inference/kernel.py#L431) |
| `A·X` | `hc_pre(x, pre_mix)` | [model.py:959](DeepSeek-V4.1-Flash/inference/model.py#L959) |
| `B·X + C·F(...)` | `hc_post(x, residual, post, comb)` | [model.py:964](DeepSeek-V4.1-Flash/inference/model.py#L964) |

Chi tiết "chia RMS **sau** phép chiếu" (mục 2.4.1: *"the RMS division is applied after the projection"*) thấy rõ ở `hc_mixes`:

```python
rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
mixes = F.linear(x, hc_fn) * rsqrt          # chiếu trước, nhân 1/RMS sau
```

**Chỗ thể hiện "Single-Pass" (dùng `A_{l-1}`)** — [`Block.forward`](DeepSeek-V4.1-Flash/inference/model.py#L970):

```python
residual = x
attn_pre, attn_post, attn_comb = self.hc_mixes(x, ...)   # tính (A, B, C) từ X hiện tại
x = self.hc_pre(x, pre_mix)          # ← nhưng trộn đầu vào bằng pre_mix của khối TRƯỚC (A_{l-1})
x = self.attn(self.attn_norm(x), ...)
x = self.hc_post(x, residual, attn_post, attn_comb)       # B·X + C·F(...)

residual = x
ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, ...)
x = self.hc_pre(x, attn_pre)         # ← MoE dùng A của attention (khối trước nó)
...
return x, ffn_pre                    # ← A của MoE được chuyển sang cho attention của lớp sau
```

Docstring của hàm cũng nói đúng ý này: *"Each sub-block's own `hc_mixes` produces the mix for the next one"*. Khối đầu tiên dùng `make_identity_pre_mix` ([model.py:1162](DeepSeek-V4.1-Flash/inference/model.py#L1162)) — chỉ chọn bản sao số 0.

> Tại sao lại làm vậy? Vì `A_l` phải đợi duyệt hết `X_l` mới tính xong, nên không thể vừa đọc `X_l` vừa trộn. Dùng `A_{l-1}` (đã có sẵn) thì một lần đọc `X_l` làm được cả hai việc → gộp được thành 1 kernel "Mega-mHC", giảm một nửa lưu lượng bộ nhớ: từ `(4n+4)d` xuống `(2n+2)d`.

### 4.8. Công thức (3)–(5) — mHC nhiều bước (bản cũ của V4)

```
X_l = B_{l-1}·X_{l-1} + C_{l-1}·Y_{l-1}     (3)  ← hc_post
(A_l, B_l, C_l) = H(X_l)                    (4)  ← hc_mixes
X̂_l = A_l·X_l                               (5)  ← hc_pre
```
Code tham khảo vẫn gọi 3 hàm riêng này (dễ đọc), chỉ khác là `hc_pre` nhận hệ số "lệch một khối" như mục 4.7. Kernel gộp Mega-mHC nằm trong thư viện DeepGEMM, **không** có trong thư mục này.

### 4.9. Engram (mục 2.4.2)

**Bài báo:** nén tokenizer, băm nhiều head, cổng theo ngữ cảnh; n-gram bậc {2, 3, 4}, 8 head băm, mỗi bậc 2048 chiều, kích thước bảng là các **số nguyên tố khác nhau**; đặt ở lớp 1 và 14; **bỏ** tích chập nhân quả ngắn.

**Code:**

1. **Nén tokenizer** — [`build_compressed_token_map`](DeepSeek-V4.1-Flash/inference/engram.py#L17): chuẩn hoá Unicode, bỏ dấu, viết thường... để `" The"`, `"the"`, `"THE"` thành cùng một id (99.092 id = `engram_compressed_vocab_size`).
2. **Băm n-gram** — [`NgramHashState.forward`](DeepSeek-V4.1-Flash/inference/engram.py#L160):
   ```python
   products = tokens.unsqueeze(2) * self.multipliers      # nhân mỗi token với một số lẻ ngẫu nhiên
   rolling = products[..., 0]
   for i in range(1, max_ngram_size):                     # i = 1,2,3 → 2-gram, 3-gram, 4-gram
       rolling = torch.bitwise_xor(rolling, products[..., i])
       hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])   # mod một số nguyên tố
   ```
   Công thức: `hash_n = (t_0·a_0 ⊕ t_1·a_1 ⊕ … ⊕ t_{n-1}·a_{n-1}) mod p_{n,head}`.
   Số nguyên tố được chọn bằng `find_next_prime` sao cho không trùng nhau ([engram.py:9](DeepSeek-V4.1-Flash/inference/engram.py#L9)).
3. **Tra bảng + cổng** — [`Engram.forward`](DeepSeek-V4.1-Flash/inference/model.py#L350):
   ```python
   kv = self.wkv(self.embed(hash_ids).flatten(-2))         # tra 3×8=24 hàng, mỗi hàng 256 chiều → chiếu
   key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
   dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5     # tích vô hướng đã chuẩn hoá
   gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(...).sqrt(), dot))   # sigmoid(±√|dot|)
   return h + gate * value                                  # cộng vào luồng residual
   ```
   Công thức: `gate = σ( sign(s)·√|s| )`, với `s = ⟨RMSNorm(h), RMSNorm(k)⟩ / √d`; đầu ra `h + gate · v`.

   Kiểm tra con số: 3 bậc n-gram × 8 head × 256 chiều = 6144 = 3 × **2048 chiều mỗi bậc** ✅. Không có tích chập (conv) nào — đúng như bài nói đã bỏ.
   Bảng lưu bằng FP8 và giải lượng tử khi tra ([`ParallelEngramEmbedding`](DeepSeek-V4.1-Flash/inference/model.py#L296)).

### 4.10. FP4 Main KV Cache (mục 2.4.4)

**Bài báo:** định dạng E2M1 (4 bit), **1 scale E4M3 cho mỗi 16 kênh**, không có scale toàn cục; lượng tử hoá **sau RoPE**; SWA KV giữ FP8; indexer dùng MXFP4 chuẩn OCP (scale E8M0, nhóm 32).

**Code** — [`Attention._compress_kv`](DeepSeek-V4.1-Flash/inference/model.py#L740):

```python
apply_rotary_emb(latent[..., -self.rope_head_dim:], freqs)     # RoPE trước
# Compressed KV uses groups of 16 with E4M3 scales; the indexer uses 32 with E8M0.
fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)   # rồi mới lượng tử FP4
```

So sánh với các chỗ khác:
- SWA KV: `act_quant(kv, fp8_block_size, ...)` → **FP8** ([model.py:708](DeepSeek-V4.1-Flash/inference/model.py#L708)).
- Indexer K/Q: `fp4_act_quant(k, fp4_block_size, True)` → FP4 với scale **E8M0**, nhóm 32 (MXFP4).

Kernel ([kernel.py:128](DeepSeek-V4.1-Flash/inference/kernel.py#L128)): `scale = amax / 6` (6 là giá trị lớn nhất của E2M1), rồi `y = clamp(x / scale, -6, 6)`. Đó là lý do bài báo nói giá trị lớn nhất biểu diễn được là `448 × 6 = 2688` (448 là max của E4M3).

> `inplace=True` nghĩa là code lượng tử hoá rồi **giải lượng tử ngay** (giả lập độ chính xác FP4 nhưng vẫn lưu tensor BF16) — cách làm đơn giản cho bản tham khảo.

### 4.11. MoE với cân bằng tải theo phương thức (mục 2.1.1)

**Bài báo:** bias hiệu chỉnh **riêng** cho token ảnh và token văn bản; bias chỉ dùng để **chọn** expert, còn trọng số vẫn lấy từ điểm gốc. SwiGLU có kẹp (clamp) ở ngưỡng 10.

**Code** — [`Gate.forward`](DeepSeek-V4.1-Flash/inference/model.py#L811):

```python
scores = F.softplus(scores).sqrt()                                  # score_func = "sqrtsoftplus"
bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)    # bias ẢNH vs bias VĂN BẢN
indices = (scores + bias).topk(self.topk, dim=-1)[1]                # bias chỉ dùng để CHỌN
weights = scores.gather(1, indices)                                 # trọng số lấy từ điểm GỐC
weights /= weights.sum(...)                                         # chuẩn hoá
weights *= self.route_scale                                         # × 1.5
```

Công thức: `s_i = √softplus(u_i)`, chọn `TopK_i(s_i + b_i^{modality})`, trọng số `g_i = 1.5 · s_i / Σ s_j`.

[`Expert.forward`](DeepSeek-V4.1-Flash/inference/model.py#L843) — SwiGLU có kẹp:
```python
up   = torch.clamp(up,   min=-10, max=10)
gate = torch.clamp(gate, max=10)
x = F.silu(gate) * up            # SwiGLU(x) = SiLU(x·W1) ⊙ (x·W3), rồi ·W2
```

[`MoE.forward`](DeepSeek-V4.1-Flash/inference/model.py#L891): cộng kết quả các expert được chọn + `shared_experts(x)` (expert dùng chung mà mọi token đều đi qua).

### 4.12. DSpark (mục 2.4.3)

**Bài báo:** 3 khối Transformer, cửa sổ 128, một lần forward ra logits cho **5 vị trí nháp**, *Markov head* nhẹ để mô hình hoá phụ thuộc giữa token nháp, *confidence head* dự đoán xác suất chấp nhận.

**Code:**
- Config: `n_mtp_layers: 3`, `dspark_block_size: 5`, `dspark_markov_rank: 256`, đọc trạng thái ẩn từ lớp 37–39 (`dspark_target_layer_ids`).
- [`DSparkBlock.forward_embed`](DeepSeek-V4.1-Flash/inference/model.py#L1131): ghép trạng thái ẩn của mô hình chính (`main_proj`), đầu vào là `[token_thật, noise, noise, noise, noise]` — 5 vị trí được dự đoán **song song** (semi-autoregressive).
- [`DSparkBlock.forward_head`](DeepSeek-V4.1-Flash/inference/model.py#L1140):
  ```python
  for i in range(self.block_size):
      logits_bias, markov_embed = self.markov_head(output_ids[:, i])   # Markov: phụ thuộc token trước
      logits[:, i].add_(logits_bias)                                   # logits = base + Markov bias
      output_ids[:, i + 1] = sample(logits[:, i], self.temperature)
  confidence = self.confidence_head(x, markov_embed)                   # xác suất được chấp nhận
  ```
- Code chỉ có phần forward; vòng lặp kiểm tra/chấp nhận nháp và bộ lập lịch theo độ tin cậy **không** có (README ghi rõ *"the speculative-decoding loop itself is out of scope"*).

### 4.13. Nhánh ảnh (mục 2.1.1)

**Bài báo:** DeepSeek-ViT dùng 2D-RoPE, **thay conv của patch embedding bằng một phép chiếu tuyến tính**, RMSNorm, SwiGLU; pixel-unshuffle 3×3 giảm số token 9 lần; MLP projector 2 lớp.

**Code** — [`vision.py`](DeepSeek-V4.1-Flash/inference/vision.py):
- `PatchEmbed`: `nn.Linear(3 * 14**2, 1024)` — đúng là **Linear**, không phải Conv.
- `get_vision_cos_sin` / `apply_rotary`: 2D-RoPE.
- `MLP`: SwiGLU; `RMSNorm`.
- `Aligner.forward`: `F.unfold(x, r, stride=r)` với `r = 3` chính là **pixel-unshuffle 3×3** (gom 9 ô lân cận vào chiều kênh), rồi `w2(gelu(w1(x)))` — MLP 2 lớp.

### 4.14. RoPE với YaRN (kéo dài ngữ cảnh)

Không phải công thức mới của bài này, nhưng cần để hỗ trợ 1M token. [`precompute_freqs_cis`](DeepSeek-V4.1-Flash/inference/model.py#L369): tần số `θ_i = base^(-2i/d)`; các chiều có bước sóng dài hơn ngữ cảnh huấn luyện (65.536) bị chia cho `factor = 16`, có đoạn chuyển tiếp tuyến tính giữa `beta_fast` và `beta_slow`. KV nén dùng `compress_rope_theta = 160000` riêng, vì một mục nén đại diện cho nhiều token.

### 4.15. SWA (cửa sổ trượt) — bộ đệm vòng

[`get_window_topk_idxs`](DeepSeek-V4.1-Flash/inference/model.py#L410) và [`Attention._window_kv`](DeepSeek-V4.1-Flash/inference/model.py#L701): SWA KV lưu trong **bộ đệm vòng** (ring buffer) 128 ô; token ở vị trí `p` được ghi vào ô `p % 128`. Đây là lý do SWA KV có kích thước **cố định**, không tăng theo độ dài chuỗi — đúng như bài báo nói ở phần Introduction.

---

## 5. Những phần trong bài KHÔNG có trong code

Code công khai chỉ để **chạy suy luận**. Các phần sau chỉ có trong bài báo:

| Nội dung trong bài | Vì sao không có |
|---|---|
| Thuật toán 1 / Công thức (7): **Sinkhorn-balanced update** cho optimizer | Là thuật toán **huấn luyện** |
| Head-wise Muon, AdamW, lịch learning rate | Huấn luyện |
| Công thức (8)–(10): **điều khiển mức độ suy luận** (`Reasoning Effort` b ∈ 1..100, phạt độ dài `r_len = −min(C_max, k(b)·ℓ/L_norm)`, `k(b) = k₀·exp(−(b−b_min)/τ)`) | Là phần thưởng trong RL. Khi dùng, chỉ cần ghi `Reasoning Effort: {b}` vào system prompt (API: max=100, high=75, low=50) |
| **SWA Bounded Replay** (Encoder và Decoder) | Tối ưu của hệ thống phục vụ thật |
| Prefill chỉ chạy encoder (lợi ích thật của CED) | Như trên — code tham khảo chạy đủ 40 lớp |
| Kernel gộp Mega-mHC, Mega-MoE, FlashMLA | Nằm ở các repo riêng: DeepGEMM, FlashMLA, TileKernels, DeepSelect |
| Quản lý KV cache bền (SSD, bộ nhớ host, LRU, 72 giờ) | Hạ tầng triển khai |
| Shadow indexers, pipeline payload (huấn luyện CSA2 phân tán) | Hạ tầng huấn luyện |
| Hệ thống sandbox agent DSec, RL bất đồng bộ, on-policy distillation | Hậu huấn luyện |

---

## 6. Gợi ý thứ tự đọc code

Với người mới, nên đọc theo thứ tự sau (mỗi bước đều đối chiếu với mục tương ứng ở trên):

1. **`inference/config.json`** — nhìn tổng thể các con số; tìm `compress_ratios`, `kv_source_layers`, `index_source_layers`.
2. **`model.py` → `ModelArgs`** (dòng 45) — đọc comment giải thích từng tham số.
3. **`model.py` → `Transformer.forward`** (dòng 1245) — luồng chạy tổng thể.
4. **`model.py` → `Block`** (dòng 909) — mHC: `hc_mixes`, `hc_pre`, `hc_post`, `forward`.
5. **`model.py` → `MoE`, `Gate`, `Expert`** (dòng 794–906) — phần dễ hiểu nhất.
6. **`model.py` → `Attention.forward`** (dòng 766), rồi `_window_kv`, `_compress_kv`, `_compress_topk_idxs`.
7. **`model.py` → `Compressor`, `Indexer`, `select_candidate_blocks`** (dòng 429–611) — trái tim của CSA2.
8. **`model.py` → `Engram`** + **`engram.py`**.
9. **`kernel.py` → `sparse_attn_kernel`, `hc_split_sinkhorn_kernel`** — khi đã quen với TileLang/CUDA.
10. **`vision.py`**, **`generate.py`**, **DSpark** — đọc sau cùng.

**Mẹo:** Chạy được `python model.py` (cần GPU + TileLang, xem `inference/requirements.txt`) sẽ dựng một mô hình **nhỏ** với trọng số ngẫu nhiên để kiểm tra kích thước tensor — rất tiện để đặt `print(x.shape)` và theo dõi dữ liệu chảy qua từng hàm.

---

### Tóm tắt một câu

> DeepSeek-V4.1-Flash là mô hình MoE đa phương thức 552B tham số, thu nhỏ KV cache xuống **890 byte/token** bằng cách: cho **nửa trên mô hình dùng KV của nửa dưới** (CED), cho **nhiều lớp dùng chung KV và lựa chọn top-k** (CSA2: Full/Reindex/Reuse + indexer phân cấp), **lưu KV bằng 4 bit** (FP4), và **không lưu KV cửa sổ trượt** mà tính lại khi cần (SWA Bounded Replay) — trong khi vẫn mạnh hơn bản V4-Flash trước đó.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (81/81): [Lịch sử DeepSeek](kien-thuc/lich-su-deepseek.md)

⬅️ Bài trước: [DeepSeek-V4.1 tổng quan](kien-thuc/deepseek-v41.md) · 🗺️ [Mục lục lộ trình](LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
