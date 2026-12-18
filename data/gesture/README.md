# UCI Gesture Phase Segmentation — bản sao nguyên vẹn của 7 tệp `*_raw.csv`

Nguồn: UCI Machine Learning Repository, bộ dữ liệu #302 — https://archive.ics.uci.edu/dataset/302/gesture+phase+segmentation  
Giấy phép: **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/) — cho phép chia sẻ và chuyển thể cho mọi mục đích, với điều kiện ghi công.  
Ghi công: Madeo, R., Wagner, P., & Peres, S. (2013). *Gesture Phase Segmentation* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5Z32C

Các tệp ở đây **không bị sửa** (cùng byte với `gesture_phase_segmentation.zip` chính thức, SHA-256 `58e7259c…2693` trong `data/CHECKSUMS.json`); SHA-256 từng tệp nằm trong `src/data.py` (`GESTURE_SHA256`) và được kiểm tra mỗi lần nạp. Chỉ 7 tệp `*_raw.csv` được dùng (các tệp `*_va3.csv` không dùng).

Vì sao có bản sao: trình duyệt (marimo WebAssembly / Molab `/wasm`) không tải trực tiếp được từ UCI (máy chủ không gửi header CORS) và không thể chạy tiến trình con. Khi chạy trên máy (Windows/Linux), `src/data.py` vẫn tải từ UCI và kiểm checksum như trước; bản sao này chỉ là đường dự phòng/trình duyệt. Hai bộ dữ liệu lớn (Hollywood Extended, YouTube Instructions) **không** được sao chép vào repo.
