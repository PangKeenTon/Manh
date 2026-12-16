# Lộ trình đọc: từ con số 0 đến hiểu ba bài báo DeepSeek

> **Tóm tắt một câu:** Đọc theo 13 chặng, từ vector và ma trận đến kiến trúc DeepSeek-V4.1. Đọc hết mất khoảng **13 giờ** học thật (đọc, ngẫm, làm bài tập), tức chừng **3 tuần, mỗi ngày 1 giờ**. Có cả lộ trình rút gọn nếu bạn vội.

## 👉 [Bắt đầu: Bài 1 · Vector](kien-thuc/vector.md)

Tài liệu nằm ở ba repo:

| Repo | Nội dung | Số chữ |
|---|---|---|
| **Manh** (repo này) | [kien-thuc/](kien-thuc/README.md) (59 trang), [bài giải thích V4.1](GIAI_THICH_DeepSeek_V4.1_Flash.md), [trang web tương tác](hoc-deepseek-v41.html) | ~41.000 |
| [hoc-deepseek-v32](https://github.com/PangKeenTon/hoc-deepseek-v32) | DeepSeek-V3.2-Exp: attention thưa DSA, bộ chỉ mục lightning indexer | ~4.700 |
| [hoc-engram](https://github.com/PangKeenTon/hoc-engram) | Engram: bộ nhớ có điều kiện, tra bảng n-gram | ~5.200 |

Vì sao đọc theo thứ tự này? Ba bài báo nối tiếp nhau về mặt ý tưởng:

```mermaid
flowchart LR
  N["Nền tảng<br/>chặng 1–5"] --> M["MoE<br/>chặng 6"]
  M --> A["V3.2: DSA<br/>chặng 7"]
  A --> B["V4.1: attention nén<br/>chặng 8"]
  N --> C["mHC<br/>chặng 9"]
  M --> E["Engram<br/>chặng 10"]
  B --> F["Tổng hợp V4.1<br/>chặng 13"]
  C --> F
  E --> F
  D["DSpark, ViT<br/>chặng 11"] --> F
  H["Huấn luyện<br/>chặng 12"] --> F
```

- **V3.2** (9/2025) là lần đầu DeepSeek cho attention "chỉ nhìn một phần": một bộ chỉ mục nhỏ chọn ra 2048 token đáng nhìn nhất.
- **Engram** (1/2026) thêm một loại "trí nhớ tra bảng" bên cạnh MoE.
- **V4.1** gộp cả hai hướng: attention nén + chọn lọc nhiều tầng (CSA2), cộng thêm Engram, mHC và DSpark.

Đọc V3.2 trước rồi mới tới V4.1 thì phần attention của V4.1 sẽ dễ hơn rất nhiều.

---

## Cách dùng lộ trình này

1. **Đọc theo đúng thứ tự trong mỗi chặng.** Trang sau thường dùng khái niệm của trang trước.
2. **Đừng cố hiểu 100% công thức ngay lần đầu.** Mỗi trang có phần "Tóm tắt một câu" và một ví dụ bằng số. Hiểu được hai phần đó là đủ để đi tiếp.
3. **Cuối mỗi chặng có câu hỏi tự kiểm tra và bài tập code** ([bai-tap/](bai-tap/README.md), chỉ cần Python + NumPy). Hãy tự trả lời trước khi mở "Gợi ý đáp án". Sai quá nửa thì đọc lại các trang tương ứng.
4. **Phần "Trong code" của mỗi trang có thể bỏ qua ở lần đọc đầu** nếu bạn chưa quen Python. Quay lại sau khi xong chặng 13.
5. **Mỗi bài có nút điều hướng** ở đầu và cuối trang: cứ bấm "Bài tiếp" là đi đúng thứ tự, kể cả khi bài nằm ở repo khác. Các bài được đánh số 1–81.
6. Đánh dấu `[x]` vào ô vuông khi đọc xong (sửa file trên máy bạn, hoặc chép danh sách ra sổ).

**Ước lượng thời gian** trong file này dựa trên tốc độ ~100 chữ/phút. Đây là tốc độ đọc chậm, có dừng lại ở công thức. Thời gian "tổng" đã cộng thêm khoảng 60% cho việc ngẫm và làm bài tập.

---

## Tổng quan 13 chặng

| # | Chặng | Số trang | Đọc | Tổng | Repo |
|---|---|---|---|---|---|
| 0 | [Khởi động](#chặng-0--khởi-động-5-phút) | 0 | | 5′ | |
| 1 | [Toán nền](#chặng-1--toán-nền) | 4 | 26′ | 45′ | Manh |
| 2 | [Mạng nơ-ron và huấn luyện](#chặng-2--mạng-nơ-ron-và-huấn-luyện) | 5 | 29′ | 45′ | Manh |
| 3 | [Mô hình ngôn ngữ](#chặng-3--mô-hình-ngôn-ngữ) | 4 | 18′ | 30′ | Manh |
| 4 | [Transformer](#chặng-4--transformer) | 8 | 42′ | 70′ | Manh |
| 5 | [Chạy mô hình trên phần cứng](#chặng-5--chạy-mô-hình-trên-phần-cứng) | 10 | 58′ | 95′ | Manh |
| 6 | [Mixture of Experts](#chặng-6--mixture-of-experts) | 2 | 14′ | 25′ | Manh |
| 7 | [Attention thưa và bài báo V3.2](#chặng-7--attention-thưa-và-bài-báo-deepseek-v32) | 13 | 62′ | 100′ | Manh + hoc-deepseek-v32 |
| 8 | [Attention nén của V4.1](#chặng-8--attention-nén-của-v41) | 6 | 36′ | 60′ | Manh |
| 9 | [mHC: nhiều luồng residual](#chặng-9--mhc-nhiều-luồng-residual) | 3 | 22′ | 35′ | Manh |
| 10 | [Engram: bộ nhớ tra bảng](#chặng-10--engram-bộ-nhớ-tra-bảng) | 12 | 65′ | 105′ | hoc-engram + Manh |
| 11 | [DSpark và thị giác](#chặng-11--dspark-và-thị-giác) | 2 | 12′ | 20′ | Manh |
| 12 | [Huấn luyện mô hình lớn](#chặng-12--huấn-luyện-mô-hình-lớn) | 7 | 38′ | 60′ | Manh |
| 13 | [Tổng hợp V4.1](#chặng-13--tổng-hợp-deepseek-v41) | 3 + web | 73′ | 115′ | Manh |
| | **Cộng** | **81** | **~8 giờ** | **~13 giờ** | |

---

## Lịch gợi ý

### Lộ trình đầy đủ: 3 tuần, mỗi ngày ~1 giờ (5 buổi/tuần)

| Buổi | Chặng | Mốc đạt được |
|---|---|---|
| 1 | 0 + 1 | Biết vector, ma trận, softmax là gì |
| 2 | 2 | Hiểu mô hình "học" bằng cách nào |
| 3 | 3 + nửa đầu 4 (transformer → residual) | Hiểu mô hình đoán chữ tiếp theo |
| 4 | Nửa sau 4 (rmsnorm → attention-sink) | Vẽ lại được một khối Transformer |
| 5 | Nửa đầu 5 (kv-cache → flash-attention) | Hiểu vì sao chạy mô hình tốn bộ nhớ |
| 6 | Nửa sau 5 + 6 | Hiểu lượng tử hóa, song song hóa, MoE |
| 7 | 7, phần nền + bài giải thích V3.2 | Hiểu ý tưởng DSA |
| 8 | 7, các trang chi tiết V3.2 | ✅ **Xong bài báo thứ nhất** |
| 9 | 8 | Hiểu CSA2, CED |
| 10 | 9 | Hiểu mHC và Sinkhorn |
| 11 | 10, bài giải thích Engram + 4 trang đầu | Hiểu băm n-gram |
| 12 | 10, các trang còn lại + engram.md | ✅ **Xong bài báo thứ hai** |
| 13 | 11 + 12 | Hiểu DSpark, RL, chưng cất |
| 14 | 13, trang tổng quan + nửa đầu bài giải thích V4.1 | |
| 15 | 13, nửa sau bài giải thích V4.1 + trang web | ✅ **Xong bài báo thứ ba** |

### Lộ trình nhanh: 1 ngày (~3 giờ)

Chỉ đọc các trang **in đậm** trong [kien-thuc/README.md](kien-thuc/README.md) và hai bài giải thích ngắn. Bỏ qua phần "Trong code".

1. [Token](kien-thuc/token.md) → [Embedding](kien-thuc/embedding.md) → [Mô hình ngôn ngữ](kien-thuc/mo-hinh-ngon-ngu.md)
2. [Attention](kien-thuc/attention.md) → [Transformer](kien-thuc/transformer.md)
3. [KV cache](kien-thuc/kv-cache.md) → [Prefill và decode](kien-thuc/prefill-decode.md) → [Sparse attention](kien-thuc/sparse-attention.md)
4. [Bài giải thích V3.2](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/GIAI_THICH_DeepSeek_V3.2.md)
5. [MoE](kien-thuc/moe.md) → [Bài giải thích Engram](https://github.com/PangKeenTon/hoc-engram/blob/main/GIAI_THICH_Engram.md)
6. [CSA2](kien-thuc/csa2.md) → [CED](kien-thuc/ced.md) → [DeepSeek-V4.1 tổng quan](kien-thuc/deepseek-v41.md)

Gặp thuật ngữ lạ thì bấm vào link của nó, đọc phần "Tóm tắt một câu" rồi quay lại.

### Lộ trình theo mục tiêu

| Bạn là ai / muốn gì | Bỏ qua | Đọc |
|---|---|---|
| Đã biết Transformer, muốn vào thẳng DeepSeek | Chặng 1–4 | Chặng 5 → 13 (~9 giờ) |
| Chỉ muốn hiểu bài V3.2 | | Chặng 4 (attention, mha-gqa-mla, rope), 5 (kv-cache, prefill-decode, luong-tu-hoa), 6, 7 |
| Chỉ muốn hiểu bài Engram | | Chặng 3, 4 (transformer, residual, rmsnorm), 6, 9 (mhc), 10 |
| Quan tâm hiệu năng, phần cứng | | Chặng 5 → 7 → 8, rồi [offload-prefetch](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/offload-prefetch.md) và [chi-phi-suy-luan](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/chi-phi-suy-luan.md) |
| Quan tâm cách huấn luyện | | Chặng 2 → 12, rồi [hau-huan-luyen-v32](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/hau-huan-luyen-v32.md) |

---

## Chặng 0 · Khởi động (5 phút)

Không có bài nào phải đọc. Chỉ cần nhớ ba điều:

- Bạn sẽ đi từ toán cấp 3 (vector, ma trận) đến kiến trúc của một mô hình AI thật.
- Gặp công thức khó thì đọc phần "Tóm tắt một câu" và ví dụ bằng số trước. Hiểu hai phần đó là đủ để đi tiếp.
- Cứ bấm **"Bài tiếp ➡️"** ở cuối mỗi trang.

Nếu tò mò, có thể liếc qua sơ đồ trong [DeepSeek-V4.1 tổng quan](kien-thuc/deepseek-v41.md). Đừng lo nếu chưa hiểu gì: bạn sẽ đọc kỹ trang này ở chặng 13.

---

## Chặng 1 · Toán nền

Mục tiêu: hiểu các phép tính mà mọi mô hình AI đều dùng.

- [ ] **1.** [Vector](kien-thuc/vector.md): danh sách số, tích vô hướng, độ giống nhau
- [ ] **2.** [Ma trận](kien-thuc/ma-tran.md): phép nhân ma trận = biến đổi vector
- [ ] **3.** [Softmax](kien-thuc/softmax.md): biến điểm số thành xác suất
- [ ] **4.** [Hàm kích hoạt](kien-thuc/ham-kich-hoat.md): ReLU, SiLU, vì sao cần phi tuyến

💻 **Bài tập code:** [bai-tap/chang_01_toan_nen.py](bai-tap/chang_01_toan_nen.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. Tích vô hướng của [1, 2, 3] và [4, 0, −1] là bao nhiêu?
2. Nhân ma trận cỡ 4×3 với vector cỡ 3 thì được vector cỡ mấy?
3. Softmax của [0, 0, 0] là gì? Nếu cộng 5 vào mọi phần tử thì kết quả có đổi không?
4. Vì sao một mạng chỉ gồm các phép nhân ma trận nối tiếp (không có hàm kích hoạt) không mạnh hơn một phép nhân ma trận?

<details><summary>Gợi ý đáp án</summary>

1. 1·4 + 2·0 + 3·(−1) = 1.
2. Cỡ 4.
3. [1/3, 1/3, 1/3]. Không đổi: softmax chỉ phụ thuộc vào hiệu giữa các số.
4. Tích của nhiều ma trận vẫn là một ma trận: A·(B·x) = (A·B)·x.

</details>

---

## Chặng 2 · Mạng nơ-ron và huấn luyện

Mục tiêu: hiểu mô hình "học" nghĩa là gì.

- [ ] **5.** [Mạng nơ-ron](kien-thuc/mang-no-ron.md)
- [ ] **6.** [Tham số](kien-thuc/tham-so.md): "552B tham số" nghĩa là gì
- [ ] **7.** [Hàm mất mát](kien-thuc/ham-mat-mat.md): cross-entropy
- [ ] **8.** [Gradient descent](kien-thuc/gradient-descent.md)
- [ ] **9.** [Optimizer](kien-thuc/optimizer.md): SGD, Adam

💻 **Bài tập code:** [bai-tap/chang_02_mang_no_ron.py](bai-tap/chang_02_mang_no_ron.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. Mô hình đoán đúng chữ với xác suất 0,5. Cross-entropy (dùng log tự nhiên) là bao nhiêu? Với xác suất 0,9 thì sao?
2. Gradient cho ta biết điều gì? Vì sao đi **ngược** chiều gradient?
3. Một mô hình 552B tham số lưu ở 2 byte/tham số thì cần bao nhiêu GB?

<details><summary>Gợi ý đáp án</summary>

1. −ln 0,5 ≈ 0,69; −ln 0,9 ≈ 0,105. Đoán càng chắc mà đúng thì mất mát càng nhỏ.
2. Gradient chỉ hướng làm mất mát **tăng** nhanh nhất, nên đi ngược lại để giảm mất mát.
3. 552 × 10⁹ × 2 byte ≈ 1.104 GB (khoảng 1,1 TB). Đây là lý do cần lượng tử hóa ở chặng 5.

</details>

---

## Chặng 3 · Mô hình ngôn ngữ

Mục tiêu: hiểu chatbot sinh chữ ra sao.

- [ ] **10.** [Token](kien-thuc/token.md)
- [ ] **11.** [Embedding](kien-thuc/embedding.md)
- [ ] **12.** [Mô hình ngôn ngữ](kien-thuc/mo-hinh-ngon-ngu.md): đoán token tiếp theo
- [ ] **13.** [Lấy mẫu](kien-thuc/lay-mau.md): temperature, top-p

💻 **Bài tập code:** [bai-tap/chang_03_mo_hinh_ngon_ngu.py](bai-tap/chang_03_mo_hinh_ngon_ngu.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. Embedding thực chất là phép toán gì? (Gợi ý: tra một hàng trong bảng.)
2. Temperature rất nhỏ (gần 0) làm câu trả lời thế nào? Rất lớn thì sao?
3. Vì sao mô hình phải sinh từng token một chứ không sinh cả câu một lúc?

<details><summary>Gợi ý đáp án</summary>

1. Tra hàng thứ *id* trong một ma trận cỡ (số token trong từ điển × số chiều). Hãy nhớ ý này, vì Engram ở chặng 10 cũng là "tra bảng".
2. Gần 0: luôn chọn token có xác suất cao nhất, nên ổn định nhưng lặp. Rất lớn: gần như chọn ngẫu nhiên, dễ nói nhảm.
3. Mỗi token sau phụ thuộc vào các token trước nó, kể cả token vừa sinh.

</details>

---

## Chặng 4 · Transformer

Mục tiêu: vẽ lại được một khối Transformer và giải thích từng phần. Đây là chặng **quan trọng nhất** của phần nền.

- [ ] **14.** [Transformer](kien-thuc/transformer.md): bức tranh tổng
- [ ] **15.** [Attention](kien-thuc/attention.md): Q, K, V và công thức softmax(QKᵀ/√d)V
- [ ] **16.** [Residual](kien-thuc/residual.md): đường tắt x + F(x)
- [ ] **17.** [RMSNorm](kien-thuc/rmsnorm.md)
- [ ] **18.** [FFN và SwiGLU](kien-thuc/ffn-swiglu.md)
- [ ] **19.** [RoPE](kien-thuc/rope.md): mã hóa vị trí bằng phép quay
- [ ] **20.** [MHA, GQA, MLA](kien-thuc/mha-gqa-mla.md): các cách chia "đầu" attention
- [ ] **21.** [Attention sink](kien-thuc/attention-sink.md)

💻 **Bài tập code:** [bai-tap/chang_04_transformer.py](bai-tap/chang_04_transformer.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. Trong attention, Q·K đo điều gì? V dùng để làm gì?
2. Vì sao phải chia cho √d?
3. Nếu bỏ residual, mạng 40 tầng gặp khó khăn gì khi huấn luyện?
4. MLA tiết kiệm bộ nhớ hơn MHA bằng cách nào?
5. Viết thứ tự các phép trong một khối: (norm, attention, cộng residual, norm, FFN, cộng residual).

<details><summary>Gợi ý đáp án</summary>

1. Q·K đo "token hiện tại nên chú ý bao nhiêu vào token kia". V là thông tin được lấy về, trộn theo các trọng số đó.
2. Khi d lớn, tích vô hướng có độ lớn cỡ √d. Softmax của số quá lớn gần như one-hot, khiến gradient gần bằng 0.
3. Gradient phải đi qua 40 phép biến đổi liên tiếp nên dễ tắt dần. Residual cho gradient một đường đi thẳng.
4. MLA nén K và V vào một vector "tiềm ẩn" nhỏ, rồi cache vector đó thay cho K, V đầy đủ của mọi đầu.
5. x → RMSNorm → Attention → x + … → RMSNorm → FFN (hoặc MoE) → x + …

</details>

---

## Chặng 5 · Chạy mô hình trên phần cứng

Mục tiêu: hiểu vì sao "ngữ cảnh 1 triệu token" khó, và các mẹo để chạy nhanh.

- [ ] **22.** [KV cache](kien-thuc/kv-cache.md)
- [ ] **23.** [Prefill và decode](kien-thuc/prefill-decode.md)
- [ ] **24.** [Prefix caching](kien-thuc/prefix-caching.md)
- [ ] **25.** [Phần cứng GPU](kien-thuc/phan-cung-gpu.md): băng thông nhớ và tốc độ tính
- [ ] **26.** [Kernel GPU](kien-thuc/kernel-gpu.md)
- [ ] **27.** [Flash attention](kien-thuc/flash-attention.md)
- [ ] **28.** [Lượng tử hóa](kien-thuc/luong-tu-hoa.md): FP8, FP4
- [ ] **29.** [QAT](kien-thuc/qat.md): huấn luyện có tính tới lượng tử hóa
- [ ] **30.** [Song song hóa](kien-thuc/song-song-hoa.md)
- [ ] **31.** [Speculative decoding](kien-thuc/speculative-decoding.md)

💻 **Bài tập code:** [bai-tap/chang_05_chay_mo_hinh.py](bai-tap/chang_05_chay_mo_hinh.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. Vì sao decode thường bị giới hạn bởi **băng thông bộ nhớ** chứ không phải sức tính?
2. KV cache tăng theo độ dài ngữ cảnh như thế nào: hằng số, tuyến tính hay bình phương?
3. Chuyển trọng số từ BF16 sang FP4 tiết kiệm được bao nhiêu lần bộ nhớ?
4. Speculative decoding vẫn cho kết quả **giống hệt** mô hình lớn nhờ bước nào?

<details><summary>Gợi ý đáp án</summary>

1. Mỗi bước decode chỉ sinh 1 token nhưng phải đọc toàn bộ trọng số và KV cache từ bộ nhớ, nên số phép tính trên mỗi byte đọc rất thấp.
2. Tuyến tính: mỗi token thêm một mục vào cache, ở mọi tầng.
3. 16 bit → 4 bit: 4 lần (chưa tính phần nhỏ lưu hệ số tỉ lệ).
4. Bước kiểm tra: mô hình lớn chấm lại các token nháp trong một lần chạy, rồi chỉ giữ phần khớp.

</details>

---

## Chặng 6 · Mixture of Experts

Mục tiêu: hiểu vì sao mô hình 552B tham số mà mỗi token chỉ dùng 16B.

- [ ] **32.** [MoE](kien-thuc/moe.md)
- [ ] **33.** [Cân bằng tải](kien-thuc/can-bang-tai.md)

💻 **Bài tập code:** [bai-tap/chang_06_moe.py](bai-tap/chang_06_moe.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. V4.1-Flash có 384 chuyên gia (expert) định tuyến + 1 chuyên gia dùng chung, mỗi token chọn 6. Mỗi token dùng bao nhiêu chuyên gia tất cả?
2. Nếu bộ định tuyến luôn chọn cùng vài chuyên gia, chuyện gì xảy ra?

<details><summary>Gợi ý đáp án</summary>

1. 6 + 1 = 7.
2. Vài chuyên gia bị quá tải, số còn lại không được học. Cần cơ chế cân bằng tải (ví dụ hệ số lệch bias cộng vào điểm định tuyến).

</details>

---

## Chặng 7 · Attention thưa và bài báo DeepSeek-V3.2

Mục tiêu: hiểu **bài báo thứ nhất**. Đây là "tổ tiên" trực tiếp của attention trong V4.1.

**Phần nền (repo Manh)**

- [ ] **34.** [Sliding window attention](kien-thuc/sliding-window-attention.md)
- [ ] **35.** [Sparse attention](kien-thuc/sparse-attention.md)
- [ ] **36.** [Indexer](kien-thuc/indexer.md)

**Bài báo V3.2 (repo hoc-deepseek-v32)**

- [ ] **37.** [Giới thiệu bài báo V3.2](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/README.md)
- [ ] **38.** [Bài giải thích V3.2](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/GIAI_THICH_DeepSeek_V3.2.md): đọc liền một mạch
- [ ] **39.** [DSA](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/dsa.md): công thức (1), (2)
- [ ] **40.** [Lightning indexer](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/lightning-indexer.md)
- [ ] **41.** [Hadamard](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/hadamard.md)
- [ ] **42.** [MLA hai chế độ](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/mla-hai-che-do.md)
- [ ] **43.** [KL divergence](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/kl-divergence.md)
- [ ] **44.** [Huấn luyện indexer](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/huan-luyen-indexer.md)
- [ ] **45.** [Hậu huấn luyện V3.2](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/hau-huan-luyen-v32.md)
- [ ] **46.** [Chi phí suy luận](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/chi-phi-suy-luan.md)
- [ ] **47.** [Định tuyến theo nhóm](https://github.com/PangKeenTon/hoc-deepseek-v32/blob/main/kien-thuc/dinh-tuyen-theo-nhom.md)

💻 **Bài tập code:** [bai-tap/chang_07_dsa_v32.py](bai-tap/chang_07_dsa_v32.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. DSA chọn bao nhiêu token cho mỗi truy vấn? Chi phí attention chính đổi từ O(L²) thành gì?
2. Bản thân indexer vẫn phải chấm điểm mọi token. Vì sao nó vẫn rẻ?
3. V3.2 được huấn luyện tiếp từ V3.1 qua hai giai đoạn: warm-up dày đặc rồi huấn luyện thưa. Giai đoạn warm-up huấn luyện phần nào, và dùng hàm mất mát gì?
4. Phép quay Hadamard giúp gì cho việc lưu ở FP8?

<details><summary>Gợi ý đáp án</summary>

1. k = 2048 token. Phần attention chính còn O(L·k).
2. Indexer có ít chiều, dùng ReLU thay softmax và chạy ở FP8, nên mỗi phép chấm điểm rẻ hơn nhiều so với attention đầy đủ.
3. Giữ attention dày đặc, đóng băng mô hình, chỉ huấn luyện indexer sao cho phân phối điểm của nó khớp phân phối attention thật, bằng KL divergence (~2,1 tỉ token).
4. Nó "trải đều" các giá trị ngoại lai ra mọi chiều, nên khoảng giá trị đều hơn và lượng tử hóa ít sai số hơn.

</details>

---

## Chặng 8 · Attention nén của V4.1

Mục tiêu: hiểu V4.1 đi xa hơn V3.2 thế nào: nén KV, chia sẻ KV giữa các tầng, chỉ mục nhiều cấp.

- [ ] **48.** [Nén KV](kien-thuc/nen-kv.md)
- [ ] **49.** [CSA2](kien-thuc/csa2.md): ba chế độ Full, Reindex, Reuse
- [ ] **50.** [Chia sẻ KV giữa các tầng](kien-thuc/chia-se-kv-giua-lop.md)
- [ ] **51.** [Hierarchical sparse indexer](kien-thuc/hierarchical-sparse-indexer.md)
- [ ] **52.** [CED](kien-thuc/ced.md): 20 tầng encoder + 20 tầng decoder
- [ ] **53.** [SWA bounded replay](kien-thuc/swa-bounded-replay.md)

💻 **Bài tập code:** [bai-tap/chang_08_attention_v41.py](bai-tap/chang_08_attention_v41.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. So với V3.2, indexer của V4.1 thêm "cấp" nào?
2. Trong CSA2, tầng ở chế độ Reuse lấy KV từ đâu? Tầng Reindex thì khác Reuse ở điểm nào?
3. Vì sao V4.1 vẫn giữ một cửa sổ trượt 128 token bên cạnh phần chọn top-k?

<details><summary>Gợi ý đáp án</summary>

1. Chỉ mục hai cấp: lớp 20 chấm điểm toàn bộ ngữ cảnh một lần và lập danh sách ứng viên 16.384 vị trí. Các lớp Reindex sâu hơn chỉ chấm điểm trong danh sách đó, nên chi phí của chúng không còn tăng theo độ dài ngữ cảnh.
2. Reuse dùng lại cả KV lẫn kết quả chỉ mục của tầng nguồn gần nhất. Reindex dùng KV của tầng nguồn nhưng tự chạy lại indexer để chọn top-k riêng.
3. Các token gần nhất gần như luôn quan trọng (ngữ pháp, câu đang viết dở). Giữ chúng cố định thì indexer khỏi phải "nhớ" chọn chúng.

</details>

---

## Chặng 9 · mHC: nhiều luồng residual

Mục tiêu: hiểu biến thể residual mới của DeepSeek. Engram ở chặng sau cũng dùng nó.

- [ ] **54.** [Sinkhorn](kien-thuc/sinkhorn.md): biến ma trận thành ma trận "ngẫu nhiên kép"
- [ ] **55.** [mHC](kien-thuc/mhc.md): 4 luồng residual, công thức (6)
- [ ] **56.** [Muon](kien-thuc/muon.md): optimizer dùng cho các ma trận

💻 **Bài tập code:** [bai-tap/chang_09_mhc.py](bai-tap/chang_09_mhc.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. Ma trận ngẫu nhiên kép có tính chất gì? Vì sao tính chất đó giữ cho tín hiệu không bùng nổ qua nhiều tầng?
2. V4.1 chạy Sinkhorn bao nhiêu vòng?

<details><summary>Gợi ý đáp án</summary>

1. Mọi phần tử không âm, tổng mỗi hàng và mỗi cột đều bằng 1. Nhân với nó là lấy trung bình có trọng số giữa các luồng, nên độ lớn không tăng vọt.
2. 20 vòng.

</details>

---

## Chặng 10 · Engram: bộ nhớ tra bảng

Mục tiêu: hiểu **bài báo thứ hai**, rồi xem V4.1 dùng Engram ra sao.

**Phần nền (repo Manh)**

- [ ] **57.** [Hàm băm](kien-thuc/ham-bam.md)

**Bài báo Engram (repo hoc-engram)**

- [ ] **58.** [Giới thiệu bài báo Engram](https://github.com/PangKeenTon/hoc-engram/blob/main/README.md)
- [ ] **59.** [Bài giải thích Engram](https://github.com/PangKeenTon/hoc-engram/blob/main/GIAI_THICH_Engram.md)
- [ ] **60.** [Bộ nhớ có điều kiện](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/bo-nho-co-dieu-kien.md)
- [ ] **61.** [N-gram](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/n-gram.md)
- [ ] **62.** [Nén tokenizer](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/nen-tokenizer.md)
- [ ] **63.** [Băm đa head](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/bam-da-head.md)
- [ ] **64.** [Cổng ngữ cảnh](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/cong-ngu-canh.md)
- [ ] **65.** [Tích chập ngắn](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/tich-chap-ngan.md)
- [ ] **66.** [Phân bổ thưa](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/phan-bo-thua.md)
- [ ] **67.** [Độ sâu hiệu dụng](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/do-sau-hieu-dung.md)
- [ ] **68.** [Offload và prefetch](https://github.com/PangKeenTon/hoc-engram/blob/main/kien-thuc/offload-prefetch.md)

**Quay lại V4.1 (repo Manh)**

- [ ] **69.** [Engram trong V4.1](kien-thuc/engram.md): đặt ở tầng 1 và 14

💻 **Bài tập code:** [bai-tap/chang_10_engram.py](bai-tap/chang_10_engram.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. MoE là "tính toán có điều kiện". Engram là gì có điều kiện? Hai thứ bổ sung cho nhau thế nào?
2. Vì sao dùng **nhiều** hàm băm (nhiều head) và kích thước bảng là **số nguyên tố**?
3. Cổng ngữ cảnh giải quyết vấn đề gì của việc tra bảng thuần túy?
4. Đường cong hình chữ U trong thí nghiệm phân bổ thưa nói gì? Tỉ lệ tốt nhất khoảng bao nhiêu?
5. Vì sao bảng Engram có thể để ở RAM của CPU mà gần như không làm chậm?

<details><summary>Gợi ý đáp án</summary>

1. Bộ nhớ có điều kiện: tra bảng theo n-gram, chi phí O(1). MoE lo phần cần suy luận; Engram lo phần chỉ cần "nhớ" (tên riêng, cụm từ cố định). Nhờ vậy các tầng đầu khỏi phải tốn sức tái tạo kiến thức tĩnh.
2. Một hàm băm dễ va chạm: hai n-gram khác nhau rơi vào cùng ô. Nhiều head với các hàm băm khác nhau thì ít khi cùng va chạm ở mọi head. Bảng cỡ số nguyên tố giúp phép chia lấy dư rải đều hơn.
3. Ô tra được có thể sai (do va chạm) hoặc không hợp ngữ cảnh. Cổng so sánh nó với trạng thái ẩn hiện tại để quyết định nhận bao nhiêu.
4. Dồn hết tham số cho MoE hoặc dồn quá nhiều cho Engram đều tệ. Tốt nhất là khoảng 75–80% tham số thưa cho MoE, phần còn lại cho Engram.
5. Chỉ số cần tra chỉ phụ thuộc vào các token đầu vào, nên biết trước khi tính tới tầng đó. Ta tải trước (prefetch) song song với việc tính các tầng trước; thí nghiệm với bảng 100B tham số chậm đi ≤ 2,8%.

</details>

---

## Chặng 11 · DSpark và thị giác

- [ ] **70.** [DSpark](kien-thuc/dspark.md): mô hình nháp tích hợp, đoán trước 5 token
- [ ] **71.** [Vision Transformer](kien-thuc/vision-transformer.md): cách V4.1 "nhìn" ảnh

💻 **Bài tập code:** [bai-tap/chang_11_dspark_vit.py](bai-tap/chang_11_dspark_vit.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. DSpark là trường hợp riêng của kỹ thuật nào ở chặng 5?
2. "Confidence head" trong DSpark dùng để làm gì?

<details><summary>Gợi ý đáp án</summary>

1. Speculative decoding.
2. Ước lượng khả năng từng token nháp được chấp nhận. Bộ lập lịch kết hợp ước lượng đó với thông lượng đo được của máy để chọn số token gửi đi kiểm tra cho từng yêu cầu.

</details>

---

## Chặng 12 · Huấn luyện mô hình lớn

- [ ] **72.** [Tiền huấn luyện](kien-thuc/tien-huan-luyen.md): 45T token
- [ ] **73.** [SFT](kien-thuc/sft.md)
- [ ] **74.** [Học tăng cường](kien-thuc/hoc-tang-cuong.md): GRPO
- [ ] **75.** [Chưng cất](kien-thuc/chung-cat.md)
- [ ] **76.** [Reasoning effort](kien-thuc/reasoning-effort.md): ba mức low / high / max
- [ ] **77.** [Agent](kien-thuc/agent.md)
- [ ] **78.** [Đánh giá](kien-thuc/danh-gia.md): các bộ benchmark

💻 **Bài tập code:** [bai-tap/chang_12_huan_luyen.py](bai-tap/chang_12_huan_luyen.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Tự kiểm tra**

1. Khác biệt cốt lõi giữa SFT và RL là gì?
2. GRPO tính "lợi thế" (advantage) của một câu trả lời bằng cách nào mà không cần mô hình value riêng?
3. "Chưng cất chuyên gia" trong V3.2 và V4.1 nghĩa là gì?

<details><summary>Gợi ý đáp án</summary>

1. SFT bắt chước câu trả lời mẫu có sẵn. RL tự sinh câu trả lời rồi học từ điểm thưởng.
2. Sinh một nhóm câu trả lời cho cùng câu hỏi, rồi so điểm mỗi câu với trung bình (và độ lệch chuẩn) của nhóm.
3. Huấn luyện riêng từng mô hình chuyên gia cho mỗi lĩnh vực (toán, code, agent…), rồi dùng dữ liệu của chúng để dạy một mô hình chung.

</details>

---

## Chặng 13 · Tổng hợp DeepSeek-V4.1

Mục tiêu: hiểu **bài báo thứ ba** trọn vẹn và nối công thức với code.

- [ ] **79.** [DeepSeek-V4.1 tổng quan](kien-thuc/deepseek-v41.md): đọc lại, giờ mọi link đều đã quen
- [ ] **80.** [Bài giải thích V4.1](GIAI_THICH_DeepSeek_V4.1_Flash.md): đọc liền, gồm bảng công thức ↔ dòng code
- [ ] **81.** [Lịch sử DeepSeek](kien-thuc/lich-su-deepseek.md): ôn lại cả chặng đường. Giờ bạn đã hiểu mọi thuật ngữ trong bảng dòng thời gian.
- [ ] [Trang web tương tác](hoc-deepseek-v41.html): tải về rồi mở bằng trình duyệt để ôn lại
- [ ] (Tùy chọn) Mở [model.py](DeepSeek-V4.1-Flash/inference/model.py), dò theo bảng công thức ↔ code
- [ ] (Tùy chọn) Đọc [bài báo gốc](DeepSeek-V4.1-Flash/) bằng tiếng Anh. Bạn sẽ thấy nó dễ đọc hơn hẳn.

💻 **Bài tập code:** [bai-tap/chang_13_tong_hop.py](bai-tap/chang_13_tong_hop.py) (cách chạy xem [bai-tap/README.md](bai-tap/README.md))

**Bài tập tổng kết**

1. Vẽ lại sơ đồ một token đi qua V4.1-Flash: embedding → Engram (tầng nào?) → các tầng CED với CSA2 + MoE + mHC → đầu ra → DSpark.
2. Lập bảng 3 cột "V3.2 / Engram / V4.1" cho các hàng: attention, FFN, residual, bộ nhớ, đoán trước token.
3. Giải thích cho một người bạn trong 5 phút: vì sao V4.1 chạy ngữ cảnh dài rẻ hơn V3.2? Gợi ý: KV nén, KV FP4 (khoảng 890 byte/token), chia sẻ KV giữa các tầng, chỉ mục hai cấp.

Làm được ba bài này thì bạn đã hiểu ba bài báo ở mức đủ để đọc bài báo gốc và các bài mới hơn.

---

## Sau khi đọc xong

- Đọc thẳng bài báo gốc: [V4.1](DeepSeek-V4.1-Flash/), [V3.2](https://github.com/PangKeenTon/hoc-deepseek-v32/tree/main/goc), [Engram](https://github.com/PangKeenTon/hoc-engram/tree/main/goc).
- Chạy thử [engram_demo_v1.py](https://github.com/PangKeenTon/hoc-engram/blob/main/goc/engram_demo_v1.py) trên máy có PyTorch, theo bảng dòng code trong bài giải thích Engram.
- Mỗi trang kiến thức có phần "Nguồn". Đó là chỗ bắt đầu nếu bạn muốn đi sâu hơn một chủ đề.
