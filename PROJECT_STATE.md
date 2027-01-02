# 📌 PROJECT STATE — AI Magic Editor (Streamlit Web App)

> File **Sổ Bàn Giao Sống** gắn liền thư mục dự án trên Google Drive & GitHub. Mọi máy tính và mọi tài khoản Antigravity đọc file này khi vào phiên và cập nhật lại khi chốt phiên — **không phụ thuộc lịch sử chat nội bộ, không cần bật máy cũ**.

- **Mã dự án (Repo):** `ai-magic-editor`
- **Phiên bản hiện tại:** `v3.0`
- **Phân loại:** Web App / Chỉnh sửa ảnh & tài liệu AI
- **GitHub:** https://github.com/cuongqd85/ai-magic-editor (nhánh `main`, commit `513f568`)
- **Đường dẫn làm việc chính:** `G:\My Drive\Ca nhan\Antigravaty\AI Magic`
- **Thư mục Google Drive:** `G:\My Drive\Ca nhan\Antigravaty\AI Magic`
- **Cập nhật lần cuối:** `2027-01-02 18:40:00 +07:00`
- **Ngữ cảnh chat gần nhất:** Nâng cấp giao diện **AI Magic Studio** lên kiến trúc **FastAPI (`api_server.py`) + React/Vite/Tailwind (`web-ui/`)** trên nhánh `ui-upgrade` (giữ nguyên `app.py` và `core/` làm dự phòng).

---

## 📥 Chỉ đạo mới từ Web / Điện thoại (Cloud Directives)
<!-- CLOUD_DIRECTIVES_START -->
_(Chưa có chỉ đạo mới từ Web Command Center — có thể thêm 24/7 tại https://khcc-social-pilot.cuongqd.workers.dev/#hub hoặc Telegram `/cmd ai-magic-editor <nội dung>`)_
<!-- CLOUD_DIRECTIVES_END -->

---

## ✅ Đã hoàn thành (Completed)
- Nâng cấp v3.0 (15/12/2026): Global Auto-Deskew + Reverse ROI Composite, chống đen mực chữ, làm sạch cột gradient, batch render 2-pass, ưu tiên AI localization & Canvas handoff.
- Nâng cấp giao diện Web Studio (02/01/2027, nhánh `ui-upgrade`):
  - `DESIGN.md`: Thiết kế Creative AI Studio tối giản hiện đại (Light/Dark + Modern Web Guidance).
  - `api_server.py`: FastAPI cục bộ `127.0.0.1:8766`, CORS chặt `localhost/127.0.0.1`, chống path traversal, gọi trực tiếp `core/`, serve `web-ui/dist`.
  - `web-ui/`: React 19 + TypeScript + Vite 6 + Tailwind v4 với 5 chế độ Studio đầy đủ, `<dialog closedby="any">`, Light/Dark mode.
  - `start_web_ui.ps1`: Launcher PowerShell 5.1 đồng bộ build sang `%LOCALAPPDATA%\AI_Magic\web-ui-build` tránh lỗi `EBADF` trên Google Drive ảo.

---

## 🚧 Đang làm dở (In Progress)
- Đã hoàn tất và kiểm chứng build + backend trên nhánh `ui-upgrade`, chờ coordinator kiểm toán và đẩy lên GitHub.

---

## 🎯 Bước tiếp theo (Next Actions)
- [ ] Coordinator kiểm toán nhánh `ui-upgrade`, merge vào `main` và push lên GitHub khi sẵn sàng.
- [ ] Chạy thử thực tế bằng `powershell -ExecutionPolicy Bypass -File .\start_web_ui.ps1`.

---

## 🧠 Quyết định kỹ thuật & Lưu ý quan trọng (Decisions & Constraints)
- Luôn chạy `git pull` trước khi sửa code nếu chuyển giữa nhiều máy; chờ biểu tượng Google Drive đồng bộ xong (dấu tích xanh) trước khi tắt máy.
- Không đưa file bí mật (`.env.local`, `secrets/`, `*.jks`, token) vào `PROJECT_STATE.md` hay GitHub.
- Không sử dụng bản cũ: `C:\Users\cuong\.gemini\antigravity\scratch\ai-magic-editor`
