# Thuật toán Sinkhorn (Sinkhorn–Knopp)

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 54/81** · Chặng 9: mHC: nhiều luồng residual · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [SWA bounded replay](swa-bounded-replay.md) · Bài tiếp: [mHC](mhc.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Sinkhorn là cách "cân bằng" một ma trận bằng việc lặp đi lặp lại hai bước: chuẩn hoá mọi hàng, rồi chuẩn hoá mọi cột. DeepSeek-V4.1 dùng nó ở hai chỗ rất khác nhau: trong kiến trúc (ma trận trộn của mHC) và trong optimizer (cập nhật bảng Engram và embedding).

**Cần biết trước:** [Ma trận](ma-tran.md)
**Dùng trong:** [mHC](mhc.md) · [Optimizer](optimizer.md) · [Engram](engram.md)

---

## 1. Ý tưởng gốc

Cho một ma trận số dương. Muốn mọi hàng có tổng bằng 1 **và** mọi cột có tổng bằng 1 (gọi là ma trận **ngẫu nhiên kép**, doubly stochastic). Cách làm:

1. Chia mỗi hàng cho tổng của hàng đó. Giờ hàng đã đúng nhưng cột lệch.
2. Chia mỗi cột cho tổng của cột đó. Giờ cột đúng nhưng hàng hơi lệch.
3. Lặp lại. Sinkhorn và Knopp (1967) chứng minh quá trình này hội tụ.

### Ví dụ có số (ma trận 2×2)

```
bắt đầu        chuẩn hoá hàng          chuẩn hoá cột
| 1  3 |   →   | 0.25  0.75 |   →     | 0.25/0.75  0.75/1.25 | = | 0.333  0.600 |
| 2  2 |       | 0.50  0.50 |         | 0.50/0.75  0.50/1.25 |   | 0.667  0.400 |
               (tổng cột: 0.75 và 1.25) (cột đã đúng; tổng hàng giờ là 0.933 và 1.067 → lặp tiếp)
```

Sau vài vòng, cả hàng lẫn cột đều cộng ra 1.

## 2. Ứng dụng 1: ma trận trộn B của mHC

Trong [mHC](mhc.md), ma trận 4×4 $B$ trộn 4 luồng residual với nhau. Nếu $B$ tuỳ ý, qua 40 lớp các giá trị có thể nhân lên phình to hoặc teo về 0. Ép $B$ thành ngẫu nhiên kép thì mỗi bước trộn chỉ là "trung bình có trọng số", không làm tổng tín hiệu thay đổi, nên rất ổn định.

Trong code ([`hc_split_sinkhorn_kernel`](../DeepSeek-V4.1-Flash/inference/kernel.py#L407)):

```
comb = softmax theo hàng + eps      (bước đầu: số dương, hàng cộng = 1)
comb = comb / (tổng cột + eps)
lặp 19 lần:
    comb = comb / (tổng hàng + eps)
    comb = comb / (tổng cột + eps)
```

Tổng cộng 20 vòng (`hc_sinkhorn_iters = 20`).

## 3. Ứng dụng 2: cập nhật cân bằng Sinkhorn (optimizer)

Với bảng embedding (mỗi **hàng** ứng với một token hoặc một n-gram, mỗi **cột** là một đặc trưng), V4.1 thay Adam bằng **momentum + Sinkhorn** (Thuật toán 1 trong bài):

1. Tính Nesterov momentum $\hat G_t$ (xem [Optimizer](optimizer.md)).
2. Đánh dấu và **bỏ qua các hàng gần như bằng 0**: hàng có độ dài $\rho_i \le \tau \bar\rho$, tức những token không xuất hiện trong lô này.
3. Lặp **K = 11** lần (luôn là số lẻ): lần lẻ chuẩn hoá mỗi **hàng** về độ dài 1, lần chẵn chuẩn hoá mỗi **cột** về độ dài 1.
4. Nhân với $\sqrt{n}$ để đổi "độ dài hàng bằng 1" thành "RMS hàng bằng 1".
5. Cập nhật với tốc độ học nhân 0,18 (để độ lớn bước giống Adam).

Kết quả: bước cập nhật có **RMS theo hàng và theo cột đều xấp xỉ 1**:

$$\frac{1}{n}\sum_{j}(\Delta_t)_{ij}^2 \approx 1, \qquad \frac{1}{m}\sum_{i}(\Delta_t)_{ij}^2 \approx 1$$

### Vì sao không dùng Adam?

Adam lưu thêm 2 số cho mỗi tham số. Với 196 tỷ tham số Engram, chỉ riêng trạng thái Adam đã chiếm hàng trăm GB. Sinkhorn chỉ cần **một bộ đệm momentum**, mà theo bài báo lại cho kết quả **tốt hơn** Adam. Khi huấn luyện, hệ thống còn giữ hai vector tỉ lệ cho hàng và cột qua các vòng thay vì ghi lại cả ma trận đã chuẩn hoá (mục 3.1.3).

## 4. Hai ứng dụng khác nhau thế nào

| | mHC | Optimizer |
|---|---|---|
| Ma trận | 4×4, mỗi token một ma trận | Hàng triệu × 2048 |
| Chuẩn hoá theo | Tổng (tổng = 1) | Độ dài L2 (độ dài = 1) |
| Số vòng | 20 | 11 |
| Mục đích | Giữ tín hiệu ổn định qua các lớp | Bước cập nhật đều giữa các token và đặc trưng |
| Có trong code công khai? | Có (`kernel.py`) | Không (chỉ dùng khi huấn luyện) |

## Xem thêm

- [mHC](mhc.md) · [Optimizer](optimizer.md) · [Muon](muon.md) · [Engram](engram.md)

## Nguồn

- Sinkhorn & Knopp (1967), *Concerning nonnegative matrices and doubly stochastic matrices*, Pacific Journal of Mathematics.
- Xie và cộng sự (2026), *mHC: Manifold-constrained Hyper-Connections*: https://arxiv.org/abs/2512.24880
- Scetbon và cộng sự (2025), SinkGD (Sinkhorn cho ma trận trọng số tuyến tính), được dẫn trong bài V4.1.
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 2.5, Thuật toán 1 và mục 3.1.3.

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (55/81): [mHC](mhc.md)

⬅️ Bài trước: [SWA bounded replay](swa-bounded-replay.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
