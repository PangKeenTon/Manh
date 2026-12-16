# Agent (tác tử) và gọi công cụ

<!-- lo-trinh:top:start -->
🧭 **Lộ trình: Bài 77/81** · Chặng 12: Huấn luyện mô hình lớn · [🗺️ Mục lục](../LO_TRINH_DOC.md)  
⬅️ Bài trước: [Reasoning effort](reasoning-effort.md) · Bài tiếp: [Đánh giá](danh-gia.md) ➡️
<!-- lo-trinh:top:end -->

> **Tóm tắt một câu:** Agent là mô hình ngôn ngữ chạy trong **vòng lặp**: suy nghĩ → gọi công cụ (chạy lệnh, đọc file, tìm web…) → đọc kết quả → suy nghĩ tiếp, cho đến khi xong việc. DeepSeek-V4.1 được thiết kế xoay quanh trường hợp này.

**Cần biết trước:** [Mô hình ngôn ngữ](mo-hinh-ngon-ngu.md) · [SFT](sft.md) · [KV cache](kv-cache.md)
**Liên quan:** [Học tăng cường](hoc-tang-cuong.md) · [Prefix caching](prefix-caching.md) · [CED](ced.md)

---

## 1. Vòng lặp agent

```mermaid
flowchart LR
    U[Yêu cầu] --> M[Mô hình suy nghĩ<br/>và quyết định]
    M -->|gọi công cụ| T[Scaffold chạy công cụ:<br/>shell, sửa file, test...]
    T -->|kết quả nối vào ngữ cảnh| M
    M -->|xong| A[Trả lời cuối]
```

**Scaffold** (khung, harness): chương trình bao quanh mô hình, định nghĩa công cụ, chạy chúng, quản lý ngữ cảnh. Ví dụ: Claude Code, Codex, OpenCode, mini-SWE, DeepSeek Harness.

## 2. Gọi công cụ trông như thế nào (DSML)

Mô hình sinh ra một khối đặc biệt; scaffold phân tích khối đó và chạy công cụ:

```
<｜DSML｜ calls>
<｜DSML｜ invoke name="bash">
<｜DSML｜ parameter name="command">ls -la</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>
```

(V4.1 có **khoảng trắng** trước `calls`, `invoke`, `parameter`; V4 dùng `tool_calls` không có khoảng trắng.) Mã: `encode_arguments_to_dsml` và `parse_tool_calls` trong [`encoding.py`](../DeepSeek-V4.1-Flash/encoding/encoding.py#L890).

## 3. Vì sao agent đặt ra yêu cầu đặc biệt về hệ thống

| Đặc điểm của agent | Hệ quả | V4.1 giải quyết bằng |
|---|---|---|
| Ngữ cảnh rất dài (hàng trăm nghìn token) | KV cache khổng lồ | [CSA2](csa2.md), [KV FP4](luong-tu-hoa.md): 890 byte/token |
| Mỗi lượt chỉ thêm một ít (kết quả công cụ) | Phải nối tiếp KV cũ | [Prefix caching](prefix-caching.md), lưu KV ≥ 72 giờ |
| Công cụ có thể chạy lâu (vài phút) | KV dễ bị xoá trong lúc chờ | [SWA Bounded Replay](swa-bounded-replay.md) |
| Prefill liên tục | Prefill là chi phí chính | [CED](ced.md): prefill bằng nửa mô hình |
| Đầu ra dài | Decode tốn | [DSpark](dspark.md), [Reasoning effort](reasoning-effort.md) |

## 4. Bền vững qua nhiều scaffold (Bảng 4)

Cùng một mô hình, đổi scaffold: DeepSWE v1.1 dao động 65,5 (OpenCode) đến 74,2 (mini-SWE); Terminal-Bench 2.1 dao động 84,1 đến 90,6. Không phụ thuộc chặt vào một scaffold, nhờ RL trên nhiều loại scaffold và nhiều định dạng công cụ.

## 5. Đa agent (mục 5.3.5)

Chế độ **Agent Team** của DeepSeek Harness: một agent trưởng tạo các đồng đội (`spawn_teammate`), giao việc, nhắn tin qua hộp thư chung (`send_message`), theo dõi bảng nhiệm vụ chung; tất cả dùng chung một thư mục mã.

- **Huấn luyện bằng RL** với phần thưởng: hiệu quả nhiệm vụ + thưởng cộng tác + phạt **độ trễ suy ra** (độ dài đường găng trong đồ thị phụ thuộc các sự kiện).
- **Kết quả sơ bộ:** đa agent vượt đơn agent ở mọi mốc thời gian. ProgramBench: 30,04% so với 20,39% (8 giờ). FrontierSWE v2: 32,9% so với 28,2% (20 giờ).

## Xem thêm

- [Học tăng cường](hoc-tang-cuong.md) · [Đánh giá](danh-gia.md) · [DeepSeek-V4.1 tổng quan](deepseek-v41.md)

## Nguồn

- Yao và cộng sự (2022), *ReAct: Synergizing Reasoning and Acting*: https://arxiv.org/abs/2210.03629
- Yang và cộng sự (2024), *SWE-agent*: https://arxiv.org/abs/2405.15793
- DeepSeek-AI (2026), *DeepSeek-V4.1-Flash*, mục 1, 5.1, 5.3.4, 5.3.5; [encoding/README.md](../DeepSeek-V4.1-Flash/encoding/README.md).

<!-- lo-trinh:bottom:start -->
---

### ➡️ Bài tiếp theo (78/81): [Đánh giá](danh-gia.md)

⬅️ Bài trước: [Reasoning effort](reasoning-effort.md) · 🗺️ [Mục lục lộ trình](../LO_TRINH_DOC.md)
<!-- lo-trinh:bottom:end -->
