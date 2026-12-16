# Lượng tử hoá (quantization): FP8, FP4 và các định dạng số

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 28/81** · Chặng 5: Chạy mô hình trên phần cứng · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Flash attention](flash-attention.md) · Bài tiếp: [QAT](qat.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Lượng tử hoá là lưu (và tính) các con số bằng ít bit hơn, ví dụ 8 hay 4 bit thay vì 16 hay 32, để tiết kiệm bộ nhớ và tăng tốc, đổi lại một chút sai số do làm tròn.

**Cần biết trước:** [Tham số](tham-so.md) · [KV cache](kv-cache.md)
**Liên quan:** [QAT](qat.md) · [Phần cứng GPU](phan-cung-gpu.md) · [RMSNorm](rmsnorm.md)

---

## 1. Số thực dấu phẩy động trong máy tính

Một số dấu phẩy động gồm 3 phần: **dấu** (S), **mũ** (E, quyết định độ lớn), **phần định trị** (M, quyết định độ chính xác):

$$\text{giá trị} = (-1)^S \times 2^{E - \text{bias}} \times 1.M$$

Tên định dạng ghi số bit: **E4M3** = 4 bit mũ + 3 bit định trị (+1 bit dấu = 8 bit).

| Định dạng | Bit | Cấu trúc | Lớn nhất | Ghi chú |
|---|---|---|---|---|
| FP32 | 32 | E8M23 | ~3,4×10³⁸ | Chuẩn, chính xác |
| BF16 | 16 | E8M7 | ~3,4×10³⁸ | Tầm như FP32 nhưng ít chính xác hơn; phổ biến khi huấn luyện |
| FP8 **E4M3** | 8 | E4M3 | 448 | Dùng cho trọng số, hoạt hoá, và làm scale |
| FP8 E5M2 | 8 | E5M2 | 57.344 | Tầm rộng hơn, thô hơn |
| **E8M0** | 8 | chỉ có mũ | 2¹²⁷ | Chỉ biểu diễn luỹ thừa của 2; dùng làm scale |
| FP4 **E2M1** | 4 | E2M1 | 6 | Chỉ có 16 giá trị |

### 16 giá trị của E2M1

$$0,\ \pm0.5,\ \pm1,\ \pm1.5,\ \pm2,\ \pm3,\ \pm4,\ \pm6 \quad (\text{và } -0)$$

## 2. Lượng tử hoá theo khối (block scaling)

Chỉ 16 giá trị thì không biểu diễn nổi số 0,003 hay số 250. Giải pháp: chia dữ liệu thành **khối** nhỏ, mỗi khối có một **hệ số tỉ lệ** (scale) riêng:

$$x \approx s \times q, \qquad s = \frac{\max|x_{\text{khối}}|}{6}, \qquad q = \text{làm tròn}(x / s) \in \text{E2M1}$$

### Ví dụ có số (khối 4 số)

```
x     = [0.30, -1.20, 2.70, 0.05]
max|x| = 2.70 → s = 2.70/6 = 0.45
x/s   = [0.67, -2.67, 6.00, 0.11]
làm tròn về E2M1: [0.5, -3, 6, 0]
khôi phục s×q = [0.225, -1.35, 2.70, 0]
sai số        = [0.075, 0.15, 0, 0.05]
```

Khối càng nhỏ thì sai số càng nhỏ (scale bám sát dữ liệu hơn), nhưng tốn thêm bộ nhớ cho scale.

## 3. Các chuẩn FP4

| Chuẩn | Giá trị | Scale | Khối | Scale toàn cục |
|---|---|---|---|---|
| **MXFP4** (chuẩn OCP) | E2M1 | E8M0 (luỹ thừa 2) | 32 | không |
| **NVFP4** (NVIDIA) | E2M1 | E4M3 | 16 | có (FP32) |
| **KV chính của V4.1** | E2M1 | E4M3 | 16 | **không** |

Scale E4M3 chính xác hơn E8M0 (không bị ép về luỹ thừa của 2), khối 16 mịn hơn khối 32.

## 4. DeepSeek-V4.1 lượng tử hoá những gì

| Dữ liệu | Định dạng | Vì sao |
|---|---|---|
| Phần lớn trọng số | FP8 (scale theo khối) | Nhân nhanh, ít bộ nhớ |
| Trọng số các expert MoE | FP4 | Chiếm phần lớn tham số |
| **KV chính (main KV)** | FP4 E2M1 + scale E4M3 mỗi 16 số | **Giảm dung lượng** cache (V4 dùng FP8) |
| Indexer Q và K | MXFP4 (E2M1 + E8M0 mỗi 32) | Tính điểm indexer nhanh; theo chuẩn OCP để chạy trên nhiều loại phần cứng |
| SWA KV | FP8 | Nhạy với sai số hơn nên giữ 8 bit |
| Bảng Engram | FP8 | Bảng tra rất lớn |

### Vì sao không cần scale toàn cục cho KV

Bài báo lập luận (mục 2.4.4): sau [RMSNorm](rmsnorm.md), mọi giá trị trong vector KV có trị tuyệt đối không quá ≈ √512 ≈ 22,6 (thực tế ~10), trong khi FP4 + scale E4M3 biểu diễn được tới **448 × 6 = 2688**. Bỏ scale toàn cục không làm giảm độ chính xác mà bố cục cache lại đơn giản hơn.

### KV FP4 có làm tính toán nhanh hơn không?

Không phải mục đích chính. KV FP4 được **giải lượng tử** về số chính xác hơn trước khi tính attention; mục đích là **giảm dung lượng** ở HBM và SSD. Nhờ vậy dùng được định dạng chính xác hơn (scale E4M3) mà không cần phần cứng hỗ trợ nhân trực tiếp định dạng đó.

## 5. Trong code

[`fp4_quant_kernel`](../DeepSeek-V4.1-Flash/inference/kernel.py#L128):

```
amax = max |x| trong khối
s    = amax / 6                           (E4M3, cho KV)  hoặc  làm tròn lên luỹ thừa 2 (E8M0, cho indexer)
y    = cast_FP4(clamp(x / s, -6, 6)) * s  (inplace: lượng tử rồi giải lượng tử ngay)
```

Gọi ở [`Attention._compress_kv`](../DeepSeek-V4.1-Flash/inference/model.py#L761): `fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)`, ngay **sau** khi xoay [RoPE](rope.md).

Chế độ `inplace=True` lượng tử hoá rồi khôi phục ngay, tức là chỉ **giả lập** sai số FP4 trên tensor độ chính xác cao. Đây là cách làm đơn giản của code mẫu; hệ thống thật lưu đúng 4 bit.

## 6. Đánh đổi

- **Lợi:** bộ nhớ giảm 2 đến 4 lần; tính nhanh hơn trên phần cứng hỗ trợ.
- **Hại:** sai số làm tròn. Mô hình cần được huấn luyện để quen với nó, xem [QAT](qat.md).

## Xem thêm

- [QAT](qat.md) · [KV cache](kv-cache.md) · [Phần cứng GPU](phan-cung-gpu.md)

## Nguồn

- OCP (2023), *Microscaling Formats (MX) Specification v1.0*: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
- Rouhani và cộng sự (2023), *Microscaling Data Formats for Deep Learning*: https://arxiv.org/abs/2310.10537
- NVIDIA (2025), *Introducing NVFP4*: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
- Micikevicius và cộng sự (2022), *FP8 Formats for Deep Learning*: https://arxiv.org/abs/2209.05433
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.4.4.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (29/81): [QAT](qat.md)

⬅️ Bài trước: [Flash attention](flash-attention.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
