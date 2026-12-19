# Dữ liệu — nguồn gốc, kiểm tra và căn chỉnh

## Nguồn và checksum
| Tệp | Nguồn | Kích thước | SHA-256 |
|---|---|---|---|
| `data/raw/data.tar.gz` | Tác giả TW-FINCH, KIT bwSync&Share công khai: https://bwsyncandshare.kit.edu/s/GtWYdcHckJNtRzJ → `/download` (ETag `1cd0114b83b213a2fd4ad6dd8c0399ba`, Last-Modified 2021-11-27) | 4 045 063 655 B | `83e52d4b1bb6785e0338824758ff0b801626a9807cf9aab5b5d867e45adf10f1` |
| `data/raw/gesture_phase_segmentation.zip` | UCI ML Repository #302: https://archive.ics.uci.edu/static/public/302/gesture+phase+segmentation.zip | 1 943 494 B | `58e7259cf700fa5001ade8983bea853508c529ede030e97e76decb9952352693` (khớp giá trị kỳ vọng) |

Tác giả không công bố SHA-256 cho tar. Chúng tôi kiểm tra HTTP 206/200, `Content-Type: application/gzip`, magic `1f 8b`, kích thước đúng 4 045 063 655 byte và Content-Range khi resume, rồi ghi SHA-256 vào `data/CHECKSUMS.json`. Dữ liệu thô không đưa vào Git (`.gitignore`). Giấy phép phân phối lại của các tập đặc trưng (do CTE/SCT/Alayrac cung cấp) không rõ ràng, nên chúng tôi **không** đăng lại lên HF/Kaggle. README chỉ dẫn về nguồn chính thức kèm checksum. Bằng chứng về giấy phép và kết quả tìm bản sao: `docs/DATA_HOSTING.md`. Riêng UCI Gesture (CC BY 4.0) có bản sao 7 tệp trong `data/gesture/` (xem mục cuối).

Tái tạo: `scripts\fetch_data.py authors|gesture` → `scripts\prepare_data.py extract Hollywood_extended YTI` → `scripts\prepare_data.py cache Hollywood_extended YTI gesture`. Trích xuất dạng stream chỉ giữ tệp thường dưới `Action_Segmentation_Datasets/<tên>/`, từ chối đường dẫn tuyệt đối, `..` và link. Manifest có SHA-256 của từng tệp ở `data/processed/*_manifest.json`.

## Hollywood Extended
- 937 tệp đặc trưng `features/NNNN.all.txt` và 937 tệp GT tương ứng, không thiếu video nào. Không có thư mục activity, nên K chuẩn dùng chung cho toàn tập.
- Mỗi tệp đặc trưng có **65 cột: cột 0 là chỉ số frame 0..N−1** (đã kiểm tra liên tục ở cả 937 tệp) và 64 cột IDT. Cột 0 bị loại, còn lại 64-D như Table 2. (Driver Python của tác giả đọc cả 65 cột.)
- **Lệch độ dài**: 849/937 video có số dòng đặc trưng ≠ số nhãn GT, chênh lệch từ −7 đến +11, trung bình |Δ| = 4.1 frame. Không có thông tin căn chỉnh. Chính sách đã khai báo: cả hai bắt đầu từ frame 0, nên cắt về độ dài ngắn hơn. (Driver Python của tác giả không xử lý trường hợp này, `sklearn` sẽ báo lỗi.)
- Sau căn chỉnh: 781 159 frame, trung bình 833.7 frame/video (bài báo 835), background `bg` 60.5% (bài báo 61%), 16 lớp hành động + `bg`. Trung bình 2.92 nhãn khác nhau/video, nên K chuẩn = 3 (trùng bảng K của tác giả).
- Kiểm tra byte: trích từ tệp `.part` (giai đoạn phát triển) và từ archive đã xác minh cho SHA-256 từng tệp giống hệt nhau.

## YTI (Inria Instructional Videos)
- `features/<activity>/<video>.txt`: 5 activity, **149 video** (repot_0026 không có trong archive; bài báo ghi 150). 3000-D, không có cột chỉ số, **có giá trị âm** (min −0.41), nên G_f ∈ [0, 2].
- `groundTruth/<video>` khớp độ dài đặc trưng ở cả 149/149 video. Các tệp `<video>_idt` dài khoảng 10× (nhịp frame IDT) và không được dùng.
- Background là nhãn `-1` (mapping: `-1 bg`), chiếm 63.4% frame (bài báo 63.5%). Trung bình 516.6 frame/video (bài báo 520).
- K chuẩn theo activity (tính cả background): changing_tire 10, coffee 8, cpr 6, jump_car 10, repot 7 (trùng bảng K của tác giả).

## UCI Gesture Phase Segmentation (tập mới)
- 7 tệp `*_raw.csv` (a1, a2, a3, b1, b3, c1, c3), tổng **9 901 dòng** (khớp). 18 toạ độ (lh, rh, head, spine, lw, rw × xyz), `timestamp`, `phase`. Timestamp tăng nghiêm ngặt trong mọi tệp, nên thứ tự thời gian = thứ tự tệp.
- Đặc trưng = 18 toạ độ. Loại `timestamp` và `phase` khỏi appearance.
- **b1_raw.csv có đúng 1 dòng nhãn "Preparação"** (dòng dữ liệu 0-based 324). Nhãn này được chuẩn hoá thành `Preparation` khi đánh giá, cách xử lý được ghi trong manifest.
- Từ vựng 5 pha: Rest, Preparation, Stroke, Hold, Retraction, nên K = 5 cố định. Các pha lặp lại nhiều lần (nhiều đoạn liên tục cùng nhãn). Phân cụm gom theo nhãn chứ không theo đoạn.
- Các tệp `*_va3.csv` (đặc trưng đã xử lý: vận tốc/gia tốc) không được dùng.

## Bản sao Gesture trong repo (T31)

data/gesture/*_raw.csv là bản sao **nguyên byte** của 7 tệp UCI #302 (CC BY 4.0, ghi công trong data/gesture/README.md), dùng cho chế độ trình duyệt (WebAssembly) vì UCI không gửi CORS. SHA-256 từng tệp nằm trong src/data.py và được kiểm mỗi lần nạp; .gitattributes tắt chuyển đổi EOL để blob trên GitHub giữ đúng byte. Hollywood Extended và YTI không được sao chép.
