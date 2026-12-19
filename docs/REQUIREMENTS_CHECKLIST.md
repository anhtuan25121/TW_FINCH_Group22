# Đối chiếu yêu cầu đồ án (trang môn học: Phân cụm và ứng dụng) → sản phẩm

Trạng thái được cập nhật sau mỗi lần xác minh; chỉ ghi PASS khi có bằng chứng ở cột cuối. Bản cuối cùng nằm trong `docs/AUDIT.md` và `docs/PUBLICATION_STATUS.md`.

| # | Yêu cầu | Sản phẩm | Bằng chứng |
|---|---|---|---|
| 1 | Bài báo trong danh sách; nhóm không trùng bài | TW-FINCH CVPR 2021; bảng đăng ký chỉ có nhóm 22 chọn bài này (niêm yết ≠ phê duyệt) | `docs/SCOPE.md` |
| 2 | Phần A: bối cảnh, ≥2 phương pháp tiền nhiệm, đóng góp phân loại | Mục I–II báo cáo (FINCH, K-Means, Mallow, CTE, phổ) | `Report.pdf` |
| 3 | Phần A: ký hiệu, pipeline, từng thành phần, độ phức tạp | Mục III, hình pipeline vẽ lại | `report/figures/` |
| 4 | Phần A: ≥3 điểm mạnh, ≥2 hạn chế, ≥2 hướng phát triển | Mục phân tích phê bình | `Report.pdf` |
| 5 | Cài đặt lại độc lập, không chép mã tác giả; Python ≥3.9; thư viện cho phép | `src/model.py`, mã tác giả chỉ là hộp đen so sánh | `docs/FREEZE.md`, tests |
| 6 | Bảng bài báo vs của nhóm + sai lệch tương đối + phân tích | Bảng của notebook 01/02 và báo cáo | `results/`, `docs/AUDIT.md` |
| 7 | ≥1 ablation ngoài bài báo | Ablation α (03), độ nhạy K (05), hiệu ứng ghép cặp | `results/T08*` |
| 8 | ≥1 tập dữ liệu ngoài bài báo | UCI Gesture Phase Segmentation (04) | `results/T09_gesture` |
| 9 | ≥3 độ đo (ACC Hungarian, NMI, ARI) | MoF/ACC, NMI, ARI, IoU, F1 | `src/metrics.py` |
| 10 | Docstring, `random_state` cố định | Có (seed 42, K-Means 42–46) | tests |
| 11 | Notebook marimo, mỗi thí nghiệm một cái, chạy từ trạng thái sạch | 01–04 bắt buộc + 05 bổ sung; chạy sạch trong tiến trình riêng | `docs/AUDIT.md`, `docs/T15_T18_SUMMARY.md` |
| 12 | Notebook xuất bản trên Molab, link công khai trong README | 5 link xem trước tĩnh (ẩn danh); WebAssembly: 04 tính toán thật, 01/02/03/05 hiển thị kết quả đã lưu (0 lỗi); Molab Cloud Server chưa xác minh | `docs/PUBLICATION_STATUS.md`, README mục "Chế độ chạy" |
| 13 | Một dự án W&B công khai, link trong README, mỗi kết quả khớp một run | 74 run cuối → `tw-finch-group22` | `docs/WANDB_REMOTE_VERIFY.json` |
| 14 | Dữ liệu quá lớn host trên HF/Kaggle, ưu tiên bản công khai có sẵn; README ghi tên/phiên bản/nguồn/SHA-256; notebook tự tải & chuẩn bị | tự tải từ nguồn chính thức + checksum (`src/data.py`). **Đáp ứng một phần**: chưa có bản HF/Kaggle (không tìm thấy bản sao, không có quyền đăng lại) | `docs/DATA_HOSTING.md`, `docs/DATA.md`, `tests/test_data_autoload.py` |
| 15 | Repo công khai, cấu trúc README/Report.pdf/requirements/paper/notebooks/src/data | xem `docs/PUBLICATION_STATUS.md` | — |
| 16 | README: thành viên + MSSV, **bảng phân công**, hướng dẫn, bảng notebook↔Molab↔W&B, link W&B | Có; bảng phân công do nhóm xác nhận (không phải bằng chứng độc lập) | `README.md` |
| 17 | Report.pdf theo mẫu IEEE, thân bài 10–15 trang, đủ mục, 1 ngôn ngữ, ≥5 tài liệu liên quan | PDF XeLaTeX (Overleaf) 16 trang, thân bài ≈ 13,7 trang, IEEEtran hai cột, tiếng Việt, 16 tài liệu | `docs/REPORT_STATUS.json`, `docs/AUDIT.md` |
| 18 | Nộp một link GitHub trên Moodle | Thủ công, nhóm thực hiện | — |
