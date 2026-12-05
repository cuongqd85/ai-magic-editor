# ✨ AI MAGIC EDITOR

Ứng dụng web chỉnh sửa **Ảnh & PDF thông minh** bằng Python + Streamlit + Gemini AI (và tùy chọn Replicate AI), tương thích hoàn chỉnh cả **Windows Local (1-click)** lẫn **Linux Cloud (Streamlit Community Cloud miễn phí)**.

## 🛠️ 3 Chế độ chỉnh sửa cốt lõi
1. **✍️ Sửa & Nhận diện chữ (Ảnh & PDF nhiều trang):** Khoanh vùng chữ cũ → Gemini tự nhận diện nội dung, kiểu Font, Cỡ chữ (px), Mã màu (Hex) → Xóa chữ cũ (OpenCV Inpaint / Fill / AI Inpainting) và viết đè chữ Tiếng Việt chuẩn dấu (tích hợp sẵn bộ font `Noto Sans`, `Noto Serif`, `Roboto`, `Noto Sans Mono` trong thư mục `fonts/`) cùng thanh tinh chỉnh Size, Opacity, Góc xoay, X/Y.
2. **🧹 Xóa Vật thể & Chữ thừa (Inpainting):** Dùng Cọ vẽ (Brush), Khung chữ nhật hoặc Đa giác để tô vùng muốn xóa → Gọi **Gemini AI Inpainting**, **Replicate AI Inpainting** hoặc **OpenCV cục bộ** để xóa sạch và tái tạo nền tự nhiên, giữ nguyên độ phân giải gốc.
3. **🖼️ Ghép & Tách nền ảnh (Con dấu, Chữ ký, Logo):** Khoanh/kéo/xoay khung vị trí → Tải ảnh phụ → 1 click **Tự động xóa nền / Tách phông** → Hỗ trợ hòa trộn **Multiply** (con dấu/chữ ký tiệp tự nhiên vào vân giấy), phóng to/thu nhỏ, xoay và tinh chỉnh tọa độ X/Y.

## 💾 Xuất file
- Tải ảnh **PNG chất lượng cao**.
- Tải file **PDF hoàn chỉnh** (khi sửa PDF nhiều trang, các trang chưa chỉnh sửa được giữ nguyên vẹn).

---

## 💻 Cách chạy trên máy tính Windows (1 click)
1. Nhấp đúp vào **`run_app.bat`**.
2. Trình duyệt sẽ tự mở tại `http://localhost:8501`.
3. Mở mục **🔑 Token AI / API Key** ở thanh bên trái, nhập **Gemini API Key** và bấm **💾 Lưu cấu hình** (lưu cục bộ vào `config.local.json`, được `.gitignore` chặn tuyệt đối khi push Git).

## ☁️ Cách đưa lên mạng miễn phí (GitHub Private + Streamlit Community Cloud)
1. Tạo kho lưu trữ **Private** trên GitHub (ví dụ `ai-magic-editor`) và đẩy toàn bộ mã nguồn lên (`.gitignore` đã chặn `.venv/` và `config.local.json`).
2. Truy cập [share.streamlit.io](https://share.streamlit.io), đăng nhập bằng GitHub, chọn **Create app → Deploy a public app / Deploy from private repo**, chọn repo `ai-magic-editor`, nhánh `main`, Main file path là `app.py`.
3. Trước khi bấm Deploy, vào **Advanced settings → Secrets** và dán nội dung mẫu từ [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example):
   ```toml
   GEMINI_API_KEY = "AIzaSy_KEY_CUA_BAN"
   ```
4. Bấm **Deploy** — Streamlit Cloud sẽ tự đọc `packages.txt`, `requirements.txt` và thư mục `fonts/` để chạy mượt trên mọi thiết bị (máy tính, điện thoại, máy tính bảng).
