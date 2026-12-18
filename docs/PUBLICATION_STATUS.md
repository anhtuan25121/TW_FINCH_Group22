# Trạng thái xuất bản (xác minh thực tế, 2026-12-18)

| Hạng mục | Kết quả | Cách xác minh |
|---|---|---|
| GitHub | https://github.com/anhtuan25121/TW_FINCH_Group22 — public, nhánh `main` | GitHub API không xác thực: `private=false`; raw `Report.pdf`, `paper/paper.pdf`, notebook, session JSON đều HTTP 200 |
| W&B | https://forge.coreweave.com/wandb/natuan1802-clustering_project/tw-finch-group22 — 74 run | API: 74 run, không trùng tên, khớp manifest; 370 giá trị trung bình khớp kết quả cục bộ (`WANDB_REMOTE_VERIFY.json`); GraphQL ẩn danh trả `runCount=74` |
| Molab (xem trước tĩnh) | 5 liên kết `molab.marimo.io/github/anhtuan25121/TW_FINCH_Group22/blob/main/notebooks/<tên>.py` | Dựng bằng Edge headless, hồ sơ sạch (không đăng nhập): mã nguồn, markdown tiếng Việt, bảng kết quả hiển thị nhờ `notebooks/__marimo__/session/*.json` |
| Molab WebAssembly (`/wasm`) | `04_gesture`: **PASS** (Edge + Playwright, hồ sơ sạch, không đăng nhập; số liệu khớp bản chạy trên máy). 01, 02, 03, 05: không hỗ trợ theo thiết kế (dữ liệu 4 GB); 01 đã thử và báo lỗi rõ ràng | `src/data.py::browser_dataset`; `tests/test_data_autoload.py` |
| Molab Cloud Server | **CHƯA xác minh** | cần đăng nhập Molab của nhóm; xem trước tĩnh và WASM không phải thực thi máy chủ |
| Dữ liệu HF/Kaggle | Không đăng lại (giấy phép phân phối lại không rõ) | notebook tự tải từ nguồn chính thức (KIT của tác giả, UCI), kiểm kích thước/SHA-256, dựng cache: `src/data.py`, thử trên Gesture và Hollywood, cache giống hệt bản đã dùng |
| Báo cáo | `Report.pdf` = PDF biên dịch bằng XeLaTeX trên Overleaf từ `report/main.tex` (16 trang, thân bài ≈ 13,7 trang), kiểm tra bằng `scripts/install_compiled_pdf.py`; trạng thái ở `docs/REPORT_STATUS.json` | Phông Việt, bảng, hình, trích dẫn, số liệu khớp kết quả cuối |
