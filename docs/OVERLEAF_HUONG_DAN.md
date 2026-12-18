# Biên dịch báo cáo TW-FINCH bằng XeLaTeX trên Overleaf

Máy này không có TeX (không cài được bản XeLaTeX), nên `Report.pdf` hiện là bản ReportLab dự phòng đã kiểm tra. Làm theo các bước sau để có bản IEEEtran thật.

1. Overleaf → New Project → **Upload Project** → chọn `report/build/overleaf_TW_FINCH.zip` (đúng gói TW-FINCH, KHÔNG phải gói FINCH 2019). `main.tex` nằm ở gốc ZIP.
2. Menu (góc trên trái) → **Compiler: XeLaTeX**. TeX Live: 2023 trở lên. Main document: `main.tex`.
3. Recompile. Preamble đã có `fontspec` + TeX Gyre Termes/Cursor, `babel[vietnamese]`, và `newunicodechar` ánh xạ α, δ, τ, Σ, ℓ, ∈, ∞, ⌈⌉⌊⌋ sang phông toán để không thiếu glyph.
4. Kiểm tra: tiếng Việt đủ dấu, không có `Missing character` trong log, không `Undefined control sequence`, 10 hình hiện đủ, trích dẫn không còn `[?]`, thân bài 10–15 trang (không tính tài liệu tham khảo).
5. Tải PDF về, rồi chạy `.venv\Scripts\python -X utf8 scripts\install_compiled_pdf.py <đường dẫn PDF>`: script kiểm tra (do TeX tạo ra, 10–15 trang thân bài, tiếng Việt, số liệu khớp kết quả, không còn `[?]`), giữ bản cũ ở `report/build/Report_previous.pdf` và ghi `docs/REPORT_STATUS.json`.
6. Nếu log báo thiếu glyph, gửi lại log để sửa nguồn (`report/build_report.py`), đừng sửa tay `main.tex`.
