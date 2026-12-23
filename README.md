# Teams Copilot

Trợ lý họp kỹ thuật thời gian thực siêu nhẹ cho **Microsoft Teams (Web & Desktop), Google Meet, Zoom, Slack Huddle...** — chạy mượt trên **Ubuntu, macOS và Windows 10/11 không cần GPU**.

- **STT:** Speechmatics `linden-1` (mặc định), Deepgram Nova-3 hoặc AssemblyAI; có thể đặt nguồn dự phòng để tự chuyển khi nguồn chính thiếu key hoặc lỗi `401/402/403` (mặc định: AssemblyAI)
- **Dịch phụ đề & Gợi ý trả lời từ tài liệu dự án:** OpenAI, HHTECH hoặc Gemini, tùy key đã điền (Hybrid Mode: ưu tiên `today_update.md`, chống bịa số liệu nội bộ, hỗ trợ kiến thức kỹ thuật chung)
- **Overlay UI:** PySide6 + `qasync` (Always-on-top, 2 khung kéo giãn, nút **Save** snapshot hội thoại tiếng Anh + tự động lưu khi thoát, tự ẩn khi share màn hình trên macOS & Windows 10/11)

---

## 1. Chuẩn bị API Key (Miễn phí để bắt đầu)

1. **Key STT (cần ít nhất một):** chọn nguồn chính và dự phòng ở `stt.provider` / `stt.fallback_provider` trong `config.yaml`.
   - Speechmatics (mặc định): tạo key tại [portal.speechmatics.com](https://portal.speechmatics.com) (\$0.20/giờ) → `SPEECHMATICS_API_KEY`.
   - Deepgram: Đăng ký tại [console.deepgram.com](https://console.deepgram.com) → tạo API Key.
   - AssemblyAI (tùy chọn): Đăng ký tại [assemblyai.com/dashboard](https://www.assemblyai.com/dashboard) (có sẵn \$50 free credit, ~\$0.45/giờ streaming) → copy API Key dán vào `ASSEMBLYAI_API_KEY` trong `.env`.
2. **Key AI dịch & gợi ý (chỉ cần một):**
   - `OPENAI_API_KEY`: OpenAI chính hãng, tạo tại [platform.openai.com/api-keys](https://platform.openai.com/api-keys).
   - `HHTECH_API_KEY`: bên thứ ba, tạo tại [hhtechapi.net/portal](https://hhtechapi.net/portal/). Nội dung họp và tài liệu sẽ đi qua máy chủ của họ.
   - `GEMINI_API_KEY`: tạo tại [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

   App tự dùng key nào đã điền, ưu tiên OpenAI → HHTECH → Gemini. Muốn cố định một nơi, đổi model hoặc thêm nhà cung cấp khác theo chuẩn OpenAI: sửa `llm.provider` và `llm.providers` trong `config.yaml`.

---

## 2. Cài đặt trên Ubuntu (PipeWire / GNOME)

```bash
# 1. Cài gói hệ thống
sudo apt update && sudo apt install -y python3-venv pulseaudio-utils libxcb-cursor0

# 2. Clone repo & cài thư viện Python
git clone <YOUR_GITHUB_REPO_URL> teams-copilot
cd teams-copilot
python3 -m venv .venv
.venv/bin/pip install -e .

# 3. Tạo file cấu hình cá nhân
cp .env.example .env
cp context/today_update.example.md context/today_update.md
```

Mở `.env` và điền key STT + key AI (xem mục 1).

### Cài phím tắt toàn cục tự động (GNOME — 1 lệnh duy nhất)
```bash
.venv/bin/python scripts/setup_ubuntu_shortcuts.py
```
Phím tắt được tạo:
- **`Ctrl + Alt + Space`** → Gợi ý 2 câu trả lời tiếng Anh (`POST /suggest`)
- **`Ctrl + Alt + H`** → Ẩn / Hiện nhanh Overlay (`POST /toggle-hide`)
- **`Ctrl + Alt + P`** → Tạm dừng / Tiếp tục nghe (`POST /toggle-pause`)

*(Gỡ phím tắt: `.venv/bin/python scripts/setup_ubuntu_shortcuts.py --remove`)*

### Chạy ứng dụng trên Ubuntu
```bash
QT_QPA_PLATFORM=xcb .venv/bin/python -m src.main
```
> **Lưu ý khi share màn hình trên Ubuntu:** Chọn **Share Window/Tab** của ứng dụng cần trình bày (tránh share *Entire Screen*) hoặc bấm **`Ctrl + Alt + H`** để ẩn Overlay trước khi share.

---

## 3. Cài đặt trên macOS (Intel & Apple Silicon)

```bash
# 1. Cài Virtual Audio Driver (BlackHole 2ch)
brew install blackhole-2ch

# 2. Clone repo & cài thư viện Python (tự cài thêm sounddevice, scipy, pyobjc trên macOS)
git clone <YOUR_GITHUB_REPO_URL> teams-copilot
cd teams-copilot
python3 -m venv .venv
.venv/bin/pip install -e .

# 3. Tạo file cấu hình cá nhân
cp .env.example .env
cp context/today_update.example.md context/today_update.md
```

Mở `.env` và điền key STT + key AI (xem mục 1).

### Cấu hình âm thanh macOS (làm 1 lần)
1. Mở **Audio MIDI Setup** → bấm **`+`** (góc dưới trái) → chọn **Create Multi-Output Device**.
2. Tích chọn **Tai nghe/Loa của bạn** và **BlackHole 2ch** (bật **Drift Correction** cho BlackHole 2ch).
3. Chọn **Multi-Output Device** làm thiết bị **Speaker** trong Microsoft Teams (hoặc Output mặc định của macOS nếu dùng cho Google Meet / Zoom / nhiều app cùng lúc).
4. **Cấp quyền Microphone cho Terminal / iTerm:** *System Settings → Privacy & Security → Microphone* → bật cho Terminal (macOS yêu cầu quyền này để Python đọc được kênh input ảo từ BlackHole 2ch).

### Gán phím tắt toàn cục trên macOS
Tạo phím tắt trong **Raycast** hoặc **macOS Shortcuts** (Run Shell Script):
- **Gợi ý trả lời:** `curl -s -X POST --max-time 2 http://127.0.0.1:8765/suggest`
- **Ẩn/Hiện Overlay:** `curl -s -X POST --max-time 2 http://127.0.0.1:8765/toggle-hide`
- **Tạm dừng nghe:** `curl -s -X POST --max-time 2 http://127.0.0.1:8765/toggle-pause`

### Chạy ứng dụng trên macOS
```bash
.venv/bin/python -m src.main
```
*(Trên macOS, cửa sổ Overlay tự bật `NSWindowSharingNone` nên hoàn toàn vô hình khi share màn hình trên Teams/Meet/Zoom).*

---

## 4. Cài đặt trên Windows 10 / 11

Trên Windows **không cần cài driver âm thanh ảo** (dùng trực tiếp WASAPI Loopback của Windows) và **không cần cài phần mềm phím tắt ngoài** (tích hợp sẵn Win32 global hotkeys & chế độ ẩn khi share màn hình).

Mở **PowerShell** và chạy:

```powershell
# 1. Clone repo & tạo môi trường ảo (yêu cầu Python 3.11+)
git clone <YOUR_GITHUB_REPO_URL> teams-copilot
cd teams-copilot
python -m venv .venv
.venv\Scripts\pip install -e .

# 2. Tạo file cấu hình cá nhân
copy .env.example .env
copy context\today_update.example.md context\today_update.md
```

Mở `.env` và điền key STT + key AI (xem mục 1), sau đó chạy app:

```powershell
.venv\Scripts\python -m src.main
```

* **Âm thanh:** Tự động thu từ loa/tai nghe mặc định của Windows qua `PyAudioWPatch` (WASAPI Loopback).
* **Phím tắt toàn cục (hoạt động sẵn ngay khi mở app):**
  * **`Ctrl + Alt + Space`** → Gợi ý 2 câu trả lời tiếng Anh
  * **`Ctrl + Alt + H`** → Ẩn / Hiện nhanh Overlay
  * **`Ctrl + Alt + P`** → Tạm dừng / Tiếp tục nghe
  * **`Ctrl + Alt + S`** → Lưu snapshot hội thoại tiếng Anh
* **Ẩn khi share màn hình:** Tự động bật `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` — vô hình hoàn toàn khi share toàn màn hình trên Teams, Meet, Zoom (Windows 10 bản 2004+ / Windows 11).

---

## 5. Sử dụng hàng ngày

1. **Trước buổi họp:**
   - Bỏ tài liệu nền dự án (`.md`, `.txt`, `.pdf`) vào `context/docs/`.
   - Ghi nhanh tiến độ/blocker mới nhất vào `context/today_update.md` *(luôn được ưu tiên cao nhất nếu có mâu thuẫn với tài liệu cũ)*.
   - Ghi thuật ngữ chuyên ngành/tên riêng vào `context/glossary.txt` (mỗi dòng 1 từ/cụm).
2. **Trong buổi họp:**
   - Phụ đề tiếng Việt chạy tự động ở khung trên (các câu xã giao ngắn như `OK`, `Got it`, `Thanks` dịch cục bộ 0ms không tốn API).
   - Câu tiếng Anh hiện ngay khi người ta nói xong, bản dịch điền vào bên dưới khi có; câu dịch chậm không giữ các câu sau lại.
   - Nút **`STT: ... ▾`** đổi nguồn nhận diện giọng nói ngay trong cuộc họp. **Pause** đóng phiên STT nên không bị tính tiền lúc nghỉ.
   - Bấm **`Ctrl + Alt + Space`** (hoặc nút **`Gợi ý`**) để nhận 2 câu trả lời tiếng Anh ở khung dưới.
   - Nút **`Mic: OFF / ON`** trên Header: mặc định tắt (`OFF`); bấm **`Mic: ON`** khi bạn **đang đeo tai nghe** để thu thêm lời chính bạn nói (`[ME]`) giúp AI hiểu đủ ngữ cảnh 2 chiều (lưu ý: nếu dùng loa ngoài thì để `OFF` tránh vọng tiếng).
   - Nút **`Think: Low / Fast`** trên Header: chuyển nhanh mức suy luận của luồng Gợi ý (`Low` bám tài liệu chắc hơn ↔ `Fast` siêu nhanh).
   - Nút **`Save`** lưu snapshot hội thoại tiếng Anh vào `transcripts/meeting_YYYY-MM-DD_HH-MM-SS.md` (**không mất state**); khi đóng app sẽ tự động lưu nếu có câu mới chưa Save.
   - Thanh chi phí nhỏ dưới Header hiển thị tiền thực tế hôm nay & tháng này (lưu trong `usage/usage_YYYY-MM.json`, tự Pause nếu vượt trần ngày hoặc quá `max_session_minutes` trong `config.yaml`).
3. **Tùy chọn nâng cao (`config.yaml`):**
   - Chỉnh trần ngân sách & đơn giá trong mục `budget:` và `pricing:`.
   - Chỉnh `llm.transcript_window_sec` (mặc định `90` giây) hoặc `stt.use_keyterms` (`true`/`false`).
