# ✨ AI MAGIC EDITOR — Pro Studio v2.0

Ứng dụng web chỉnh sửa **Ảnh & PDF thông minh** bằng Python + Streamlit + Gemini AI (và tùy chọn Replicate AI), hỗ trợ cả **Windows Local (1-click)** lẫn **Linux Cloud (Streamlit Community Cloud miễn phí)**.

## 🚀 Điểm nâng cấp nổi bật ở v2.0
1. **🤖 Chế độ Ra lệnh AI (Kiểu PDFSimpli):** Không cần khoanh khung thủ công — chỉ cần gõ lệnh tự nhiên bằng tiếng Việt (*"Đổi 'Nguyễn Văn A' thành 'Trần Văn B', đổi ngày 05/12/2026 thành 14/12/2026, xóa dòng ghi chú cuối trang"*). Tích hợp thêm **Tìm & Thay thế hàng loạt** và **Sửa trực tiếp từng dòng PDF** (0 Token AI — miễn phí).
2. **🎯 Khớp chuẩn Font, Cỡ chữ, Màu mực & Baseline:**
   - **Với file PDF gốc có lớp chữ:** Đọc trực tiếp tên font, cỡ chữ (`px`), mã màu RGB và đường chân chữ (`baseline`) bằng `PyMuPDF` (khớp 100%, không đoán mò).
   - **Với file Ảnh / PDF Scan:** Đo trực tiếp **màu mực thật (lõi nét chữ)**, **màu nền thật**, **tight ink box**, **baseline** và **cỡ chữ hiệu chuẩn** bằng Computer Vision (CIELAB + Otsu) kết hợp Gemini Vision OCR.
   - Hỗ trợ **tải lên font `.ttf`/`.otf` tùy chỉnh** và bổ sung gói font tương thích metric cho Linux Cloud (`Liberation`, `Carlito`, `Caladea`).
3. **🎞️ Xóa đúng nét chữ & Hòa trộn độ thật (Scan Realism):**
   - Chế độ **Stroke Inpaint** chỉ xóa đúng nét chữ cũ, bảo toàn 100% vân giấy và đường kẻ bảng biểu.
   - Tùy chọn hòa trộn **Multiply**, làm mềm cạnh nhẹ và hạt nhiễu giấy giúp chữ mới tiệp hoàn toàn vào tài liệu scan.
4. **🧹 Xóa vật thể (AI Inpainting) & 🖼️ Tách nền Con dấu nâng cấp:**
   - Tự động căn chỉnh dịch chuyển khung hình (phase correlation) & khớp màu viền ghép khi dùng Gemini/Replicate Inpainting.
   - Tách nền con dấu/chữ ký khử bóng chụp điện thoại không đều sáng.
5. **⚡ Nhanh hơn 4×:** Chuyển sang kiến trúc Active-Mode (chỉ xử lý & render chế độ đang mở).

## 💻 Cách chạy trên máy tính Windows (1 click)
1. Nhấp đúp vào **`run_app.bat`**.
2. Trình duyệt sẽ tự mở tại `http://localhost:8501`.
3. Mở mục **🔑 Token AI / API Key** ở thanh bên trái, nhập **Gemini API Key** và bấm **💾 Lưu cấu hình**.

## ☁️ Đẩy lên GitHub & Streamlit Community Cloud
1. Chạy `git add .`, `git commit -m "Upgrade v2.0: PDFSimpli AI Command & exact font/color/baseline"`, `git push`.
2. Trên Streamlit Community Cloud, ứng dụng sẽ tự động cài thêm các gói font tương thích metric từ `packages.txt` (`fonts-liberation`, `fonts-crosextra-carlito`, `fonts-crosextra-caladea`).
