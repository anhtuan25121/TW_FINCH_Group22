# Lưu trữ dữ liệu trên Hugging Face/Kaggle: hiện trạng và bằng chứng

Ngày kiểm tra: 2026-12-19. **Trạng thái: đáp ứng một phần.**

Trang đồ án yêu cầu dữ liệu quá lớn phải được host trên Hugging Face (HF) hoặc Kaggle, ưu tiên bản công khai đã có. README ghi tên, phiên bản và nguồn; notebook tự tải và chuẩn bị dữ liệu.

| Yêu cầu | Hollywood Extended | YTI | UCI Gesture |
|---|---|---|---|
| README ghi tên, phiên bản, nguồn | Đạt | Đạt | Đạt |
| Có SHA-256 | Đạt | Đạt | Đạt |
| Notebook tự tải và chuẩn bị (chạy trên máy) | Đạt | Đạt | Đạt |
| Host trên HF/Kaggle | **Chưa đạt** | **Chưa đạt** | Không cần: đủ nhỏ, nằm trong `data/gesture/` (CC BY 4.0) |

## Dữ liệu đang dùng

Cả hai tập nằm trong một tệp `data.tar.gz` do tác giả TW-FINCH công bố (README của `ssarfraz/FINCH-Clustering`, thư mục `TW-FINCH`).

- Nguồn: https://bwsyncandshare.kit.edu/s/GtWYdcHckJNtRzJ
- Phiên bản: Last-Modified 2021-11-27, ETag `1cd0114b83b213a2fd4ad6dd8c0399ba`, 4 045 063 655 byte. Ngày 2026-12-19 máy chủ vẫn trả đúng ba giá trị này.
- SHA-256 (tính lại ngày 2026-12-19 trên tệp đã tải): `83e52d4b1bb6785e0338824758ff0b801626a9807cf9aab5b5d867e45adf10f1`. Tác giả không công bố mã băm để đối chiếu.

| Tập | Thư mục trong tar | Nội dung | Nguồn đặc trưng (mục thực nghiệm của bài báo) |
|---|---|---|---|
| Hollywood Extended | `Action_Segmentation_Datasets/Hollywood_extended` | 937 video, IDT 64 chiều, nhãn frame | Tác giả SCT (Fayyaz & Gall, CVPR 2020); video và nhãn gốc: Bojanowski và cộng sự, ECCV 2014 |
| YTI | `Action_Segmentation_Datasets/YTI` | 149 video, 3000 chiều (HOF + VGG16), nhãn frame | Alayrac và cộng sự, CVPR 2016 |

## Tìm bản sao trên HF và Kaggle

Đã tìm bằng API công khai của hai nền tảng (tên, mô tả, và toàn văn trên HF) với các từ khoá: Hollywood Extended, hollywoodext, YouTube Instructions, YTI, narrated instruction, inria, tw-finch, action segmentation, IDT. **Không tìm thấy bản sao nào của hai tập này.** Kết quả này không loại trừ bản riêng tư hoặc bản đặt tên khác.

| Kết quả gần nhất | Vì sao không dùng |
|---|---|
| HF `Moose27/action_segmentation_features` | Chỉ có Breakfast và Assembly101, đặc trưng khác; phải xin quyền truy cập |
| HF `dinggd/50salads`, `dinggd/gtea`, `dinggd/breakfast` | Tập dữ liệu khác |
| HF `amathislab/ESK_action_segmentation` | Tập dữ liệu khác (EPFL Smart Kitchen) |
| Kaggle `fedecvg/50salads-idt` | Tập dữ liệu khác; giấy phép "Unknown" |

Vì không có ứng viên nên không có bước so sánh nội dung hay SHA-256 với bản sao.

## Quyền phân phối lại

| Nguồn gốc | Nội dung tìm thấy | Kết luận |
|---|---|---|
| Trang Hollywood Extended: https://www.di.ens.fr/willow/research/actionordering/ | Không có giấy phép dữ liệu. Có thông báo: "Copyright and all rights therein are maintained by the authors or by other copyright holders", chia sẻ "on a non-commercial basis" | Không cấp quyền đăng lại |
| Trang YTI: https://www.di.ens.fr/willow/research/instructionvideos/ | Không có giấy phép hay điều khoản dữ liệu | Không rõ |
| GitHub `jalayrac/instructionVideos` | MIT; README ghi "Our code is released under the MIT License" | Chỉ nói về mã |
| GitHub `piotr-bojanowski/action-ordering` | MIT cho kho mã; dữ liệu tải riêng từ trang dự án | Không nói về dữ liệu |
| GitHub `MohsenFayyaz89/SCT` (nguồn IDT của Hollywood) | Không có tệp giấy phép | Không rõ |
| GitHub `ssarfraz/FINCH-Clustering` | MIT cho phần mềm; với dữ liệu chỉ yêu cầu "Please credit the original authors who shared the feature vectors" | Yêu cầu ghi công, không phải giấy phép |
| Tệp tar, hai thư mục đã giải nén | Không có tệp LICENSE hay README | Không rõ |

Công khai cho tải về không đồng nghĩa với cho phép đăng lại, nên nhóm **không** tải hai tập này lên HF/Kaggle.

## Cách làm hiện tại và giới hạn

`src/data.py` và `scripts/fetch_data.py` tự tải từ nguồn của tác giả, kiểm kích thước và SHA-256, rồi dựng cache khi notebook chạy trên máy.

Giới hạn: phụ thuộc vào liên kết KIT còn hoạt động; phải tải 4 GB; không tải được trong trình duyệt, nên ở đó notebook 01/02/03/05 hiển thị kết quả đã lưu.

Nhóm chỉ đăng bản sao khi các chủ sở hữu dữ liệu đồng ý bằng văn bản.
