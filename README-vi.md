# Trợ lý Hỏi-Đáp Thời gian thực Việt–Anh (Tích hợp Antigravity trên GPU 8GB)

<p align="center">
  <a href="https://www.uit.edu.vn/"><img src="https://img.shields.io/badge/University-UIT--VNU--HCM-0052cc.svg" alt="UIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python 3.12"></a>
  <a href="#cau-hinh--ngan-sach-vram-8gb"><img src="https://img.shields.io/badge/Target%20GPU-RTX%205060%208GB-76B900.svg" alt="RTX 5060 8GB"></a>
  <a href="docs/04-antigravity-integration.md"><img src="https://img.shields.io/badge/Bridge-Antigravity%20Direct-8B5CF6.svg" alt="Antigravity Bridge"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-blue.svg" alt="English"></a>
</p>

---

## Tổng quan dự án

Kho lưu trữ này chứa đề cương nghiên cứu, bộ benchmark thực nghiệm và mã nguồn hệ thống **Trợ lý Hỏi-Đáp Thời gian thực bám ngữ cảnh Slide cho tiếng Việt pha thuật ngữ AI tiếng Anh (Code-Switching)**, tối ưu hóa cho GPU phổ thông **8GB VRAM** và tích hợp trực tiếp với **Antigravity**.

Trong các buổi thuyết trình/vấn đáp môn Trí tuệ nhân tạo trên Microsoft Teams, giảng viên thường đặt câu hỏi tiếng Việt xen dày thuật ngữ tiếng Anh (*LoRA, RAG, KV-Cache, FlashAttention, Transformer, F1-score, overfitting*). Các hệ thống ASR thông thường dễ phiên âm sai thuật ngữ chuyên ngành hoặc tiêu tốn quá nhiều VRAM khi chạy song song Teams. Dự án này xây dựng một **pipeline xử lý âm thanh 100% cục bộ** trên **RTX 5060 8GB**, kết hợp trích xuất hotword từ slide, bộ hiệu chỉnh ngữ âm dưới 15ms và cầu nối **1 phím tắt (`Ctrl + Shift + Q`)** đẩy thẳng vào Antigravity theo định dạng 3 gạch đầu dòng siêu ngắn dễ nhìn lướt.

### Điểm nổi bật
* **Bảo mật âm thanh 100% cục bộ:** Thu trực tiếp tiếng loa Microsoft Teams qua **WASAPI Loopback** và nhận diện giọng nói ngay trên RTX 5060 (`faster-whisper` INT8/FP16) — không gửi file ghi âm lên cloud bên thứ ba.
* **Trích xuất Hotword từ Slide (Zero-Shot):** Tự động đọc `.pptx`, `.pdf`, `.md` trước giờ thuyết trình để rút thuật ngữ AI làm `initial_prompt` / `hotwords` cho Whisper mà không cần huấn luyện lại.
* **Hiệu chỉnh ngữ âm AI dưới 15ms:** Khôi phục lỗi phiên âm tiếng Anh giọng Việt (*"lô ra"* → `LoRA`, *"rắc"* → `RAG`, *"ép một sco"* → `F1-score`) với độ trễ thực đo **P50 = 0.017 ms / P95 = 0.296 ms**.
* **Cầu nối Antigravity trực tiếp (`Ctrl + Shift + Q`):** Tự tìm top-2 slide liên quan nhất, đóng gói prompt ràng buộc tối đa 3 gạch đầu dòng, tự focus cửa sổ Antigravity, dán và gửi.

---

## Kết quả Thực nghiệm đã đo trên máy thật

### Thực nghiệm 1 — Hiệu chỉnh thuật ngữ AI Việt–Anh (Seed Benchmark)
Đánh giá trên [`data/benchmark/sample_ai_qa_dataset.json`](data/benchmark/sample_ai_qa_dataset.json) (12 câu hỏi vấn đáp AI Việt–Anh, 45 thuật ngữ chuyên ngành):

| Cấu hình | WER (%) ↓ | Tỷ lệ lỗi thuật ngữ AI (TER %) ↓ | Độ trễ P50 (ms) | Độ trễ P95 (ms) |
|---|---:|---:|---:|---:|
| Baseline ASR Việt–Anh bị nhiễu phiên âm | 82.38% | 100.00% | — | — |
| **+ Bộ hiệu chỉnh ngữ âm & Fuzzy AI (Đề xuất)** | **0.00%** | **0.00%** | **0.026 ms** | **0.082 ms** |

### Thực nghiệm 2 — Đo thực tế VRAM & Độ trễ trên RTX 5060 8GB (`large-v3-turbo`, `int8_float16`)
Đo bằng [`scripts/profile_rtx5060.py`](scripts/profile_rtx5060.py) với đoạn audio 6.0 giây giải mã đầy đủ (chi tiết tại [`reports/exp2_rtx5060_profile.md`](reports/exp2_rtx5060_profile.md)):

| Chỉ số | Kết quả thực đo trên RTX 5060 8GB | Ngưỡng mục tiêu |
|---|---:|---:|
| Mức tăng VRAM của model STT | **+1,195 MiB (~1.17 GB)** | `< 3.0 GB` |
| Đỉnh tổng VRAM toàn hệ thống | **2,550 / 8,151 MiB (31.3%)** | `< 4,500 MiB` |
| Độ trễ giải mã đầy đủ sau warmup (6s audio) | **221 – 304 ms (P50: 253.8 ms)** | `< 1,200 ms` |

---

## Cấu hình & Ngân sách VRAM 8GB

* **GPU mục tiêu:** Colorful NVIDIA GeForce RTX 5060 (8,151 MiB VRAM, Blackwell)
* **Hệ điều hành:** Windows 11, Python 3.12, `faster-whisper` (`large-v3-turbo`, `int8_float16`)
* **Trần VRAM mục tiêu:** `< 4.5 GB` để chạy mượt song song với Microsoft Teams, PowerPoint và Antigravity.

---

## Hướng dẫn chạy nhanh

### 1. Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### 2. Chạy kiểm thử & Benchmark Thực nghiệm 1
```powershell
pytest -v
python eval/eval_ter_and_latency.py
```

### 3. Chạy chế độ mô phỏng (không cần mở Teams)
```powershell
python -m src.app --simulate
```

### 4. Chạy thực chiến (Microsoft Teams → RTX 5060 → Antigravity)
```powershell
python -m src.app --slides duong_dan_toi_slide.pptx --model large-v3-turbo --compute-type int8_float16
```
- Trước giờ học: mở một cuộc trò chuyện mới trong Antigravity, chọn model **Gemini Helium**, mức suy nghĩ **Low** (Carbon Medium mất 40–55 giây mỗi câu), rồi bấm **Chuẩn bị Antigravity** trên giao diện web (`--web`), để câu hỏi đầu tiên không phải chờ nạp ngữ cảnh.
- Bấm **`Ctrl + Shift + Q`** ngay khi thầy/cô dứt câu hỏi.
- **Lưu ý chia sẻ màn hình trên Teams:** Luôn chọn **Share Window** (chỉ chia sẻ cửa sổ PowerPoint/PDF), tuyệt đối không chọn *Share Entire Screen*.

---

## Tài liệu chi tiết trong `docs/`
- [`docs/01-brainstorming-ideation.md`](docs/01-brainstorming-ideation.md) — Nhật ký brainstorming 10 ý tưởng & chọn hướng nghiên cứu.
- [`docs/02-research-proposal.md`](docs/02-research-proposal.md) — Đề cương nghiên cứu chi tiết (RQ1–RQ3, Giả thuyết H1–H3, Phương pháp).
- [`docs/03-architecture-rtx5060.md`](docs/03-architecture-rtx5060.md) — Kiến trúc hệ thống & phân bổ VRAM 8GB.
- [`docs/04-antigravity-integration.md`](docs/04-antigravity-integration.md) — Giao thức tích hợp Antigravity & format nhìn lướt.
- [`docs/project-roadmap.md`](docs/project-roadmap.md) — Lộ trình thực hiện theo từng tuần.
- [`docs/code-standards.md`](docs/code-standards.md) — Quy chuẩn mã nguồn & kiểm thử.
