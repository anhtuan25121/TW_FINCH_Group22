# PROGRESS — TW-FINCH Group 22 (cập nhật 2026-12-18)

Hạn chót: 2026-12-19 23:59 (+07), mục tiêu nội bộ 20:00.

| Task | Trạng thái | Bằng chứng |
|---|---|---|
| T00 Scope | DONE | docs/SCOPE.md; SHA-256 PDF khớp; CORE A*; nhóm 22 đã đăng ký TW-FINCH; không xung đột |
| T01 Data | DONE | data/CHECKSUMS.json; docs/DATA.md (HE 937, YTI 149/150, Gesture 9 901) |
| T02 Setup | DONE | .venv riêng; requirements.txt (pin); scripts/run_all.ps1 + .state.json; TeX: không có engine, tải tectonic bị từ chối → PDF ReportLab + nguồn Overleaf |
| T03 Spec | DONE | docs/SPEC.md (khoá trước khi đo) |
| T04 Model | DONE | src/model.py |
| T05 Tests/Freeze | DONE | 112 tests pass trước freeze; docs/FREEZE.md; mã tác giả ghim c6cf7b6 (HEAD aed08bc lỗi NameError) |
| T06 HE | DONE | notebooks/01_hollywood.py → results/T06_hollywood |
| T07 YTI | DONE | notebooks/02_yti.py → results/T07_yti |
| T08 Ablation | DONE | notebooks/03_ablation.py → results/T08_ablation |
| T09 Gesture | DONE | notebooks/04_gesture.py → results/T09_gesture |
| T10 Reconcile/W&B | xem docs/RECONCILIATION.md, docs/WANDB_PRIVACY.md |
| T11 Report | xem report/ |
| T12 README | README.md |
| T13 Audit | docs/AUDIT.md |
| T14 Handoff | ../TW_FINCH_handoff/ |

Lệnh tiếp theo khi resume: `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1` (stage đã xong sẽ được bỏ qua).

| T10 Đối chiếu + W&B offline | DONE | docs/RECONCILIATION.md; quét riêng tư 121 run: 0 phát hiện; chưa đồng bộ |
| T11 Báo cáo | DONE (TeX BLOCKED) | Report.pdf (ReportLab), report/main.tex, report/build/overleaf_TW_FINCH.zip; thân ≈10.2 trang |
| T12 README | DONE | liên kết công khai: chưa xuất bản |
| T13 Audit | DONE | docs/AUDIT.md |
| T14 Bàn giao | DONE | ../TW_FINCH_Group22_submission, ../TW_FINCH_handoff |

| T19 Checklist yêu cầu | DONE | docs/REQUIREMENTS_CHECKLIST.md |
| T20 W&B | DONE | 74/74 run đồng bộ, docs/WANDB_REMOTE_VERIFY.json, ẩn danh OK |
| T21 Báo cáo/XeLaTeX | PARTIAL | preamble XeLaTeX + gói Overleaf mới; TeX BLOCKED (không có TeX cục bộ); Report.pdf ReportLab giữ nguyên |
| T22 GitHub | DONE | https://github.com/anhtuan25121/TW_FINCH_Group22 (main) |
| T23 Molab | PARTIAL | 5 liên kết xem trước tĩnh xác minh; chạy trên cloud chưa xác minh |
| T24 Dữ liệu | PARTIAL | tự tải + checksum (src/data.py); chưa có bản HF/Kaggle vì không có quyền đăng lại — T33, `docs/DATA_HOSTING.md` |
| T25 Tài liệu/Audit | DONE | docs/AUDIT.md, PUBLICATION_STATUS.md |
| T27 Layout IEEE | DONE | tabularx/table*, công thức xếp dòng; PDF Overleaf 16 trang đã xem trực quan |
| T28 Dọn FINCH cũ | PARTIAL | chuyển vào FINCH2019_ARCHIVE_20261218; thư mục logs còn dở (bị khóa) |
| T29 Phân công | DONE | README mục "Phân công công việc"; cập nhật theo xác nhận của nhóm ở T34 (2026-12-19) |
| T30 Báo cáo cuối | DONE | Report.pdf = PDF XeLaTeX (docs/REPORT_STATUS.json) |
| T31 Tương thích WebAssembly | DONE (phạm vi 04) | notebook 04 chạy trong trình duyệt; 01/02/03/05 không hỗ trợ theo thiết kế; Cloud Server chưa xác minh |
| T32 Chế độ kết quả đã lưu | DONE | 01/02/03/05 hiển thị kết quả đã commit trong trình duyệt (không tính lại), ô native được bọc bằng `PREVIEW`; 04 vẫn tính thật; Cloud Server chưa xác minh |
