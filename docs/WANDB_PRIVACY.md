# W&B — theo dõi thực nghiệm và quyền riêng tư (T10)

- Project **mới, riêng cho đề tài này**: `tw-finch-group22`. Project FINCH cũ không được đụng tới (không đọc, không ghi, không sync).
- Chế độ mặc định: **offline** (`WANDB_MODE=offline`, xem `src/utils.py::Tracker`). Chưa có uỷ quyền upload, nên **chưa sync** run nào.
- Cài đặt: `x_disable_meta`, `x_disable_machine_info`, `x_disable_stats`, `x_save_requirements=False`, `disable_git`, `disable_code`, `console="off"`, `host="anonymous"`. Config chỉ chứa thiết lập, seed, phiên bản thư viện và SHA-256 mã (không có đường dẫn, hostname hay thông tin phần cứng).
- Mỗi cấu hình (notebook × phương pháp × K × seed × α) là một run có tên ổn định, ví dụ `T06-HE-twfinch-avg`, `T07-YTI-A-kmeans-avg-s43`, `T08-YTI-A-twfinch-avg-a0.5`. Run gồm metric từng video, summary và tệp CSV kết quả theo video.

## Pilot (trước mọi thực nghiệm)
Run `pilot-privacy` (offline) có config, một metric và một tệp. Nhóm quét `run-*.wandb` và `files/`: không có hostname, đường dẫn tuyệt đối, email hay token. Chuỗi duy nhất khớp là giá trị `"os": "Windows"` trong config (tên hệ điều hành). `logs/debug*.log` có đường dẫn cục bộ, nhưng các tệp này **không** được `wandb sync` tải lên và nằm trong `logs/` (bị gitignore).

## Kiểm tra trước khi upload
```powershell
.venv\Scripts\python scripts\wandb_privacy_check.py      # phải in "pass": true
```
Kết quả lần quét gần nhất nằm ở `docs/WANDB_PRIVACY_SCAN.json`.

## Đồng bộ an toàn (chỉ khi nhóm đồng ý công khai)
```powershell
.venv\Scripts\wandb login                      # tài khoản của nhóm, không lưu key vào repo
.venv\Scripts\python scripts\wandb_privacy_check.py
.venv\Scripts\wandb sync --project tw-finch-group22 logs\wandb\offline-run-*
```
Sau đó: đặt project ở chế độ **Public** trên wandb.ai (Settings → Privacy), mở link project trong cửa sổ ẩn danh để kiểm tra truy cập không cần đăng nhập, rồi chạy `scripts\make_readme.py --wandb https://wandb.ai/<entity>/tw-finch-group22`. Không ghi link nào vào README trước khi kiểm tra ẩn danh.
