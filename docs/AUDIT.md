# AUDIT (T13) — sinh bởi scripts/audit.py

Thời điểm: 2026-12-19 16:46:26 (giờ máy, +07)

| Kiểm tra | Trạng thái | Bằng chứng |
|---|---|---|
| pip check (.venv) | **PASS** | No broken requirements found. |
| pytest (.venv) | **PASS** | 295 passed in 60.85s (0:01:00) (62s) |
| marimo check | **PASS** | no issues |
| freeze hashes unchanged | **PASS** | all frozen files match |
| Report.pdf numbers = results | **PASS** | {"HE twfinch MoF": "54.2", "HE twfinch IoU": "37.0", "HE gt IoU": "38.7", "YTI-A MoF": "57.8", "Gesture MoF": "39.8"} |
| report length | **PASS** | 16 pages total; main body ~13.7 pages before references |
| simulated git staging | **PASS** | 248 files, 13.1 MB; >20MB: none; secrets: none; forbidden: none |
| required submission files | **PASS** | all present |
| paper.pdf SHA-256 | **PASS** | 349e71c70e55c961537a9fbb8cf413bcbbe402896c783c0140388bd5fa8b1201 |
| public link: github | **PASS** | https://github.com/anhtuan25121/TW_FINCH_Group22 |
| public link: wandb_project | **PASS** | https://forge.coreweave.com/wandb/natuan1802-clustering_project/tw-finch-group22 |
| public Molab links | **PASS** | {'01_hollywood': 'https://molab.marimo.io/github/anhtuan25121/TW_FINCH_Group22/blob/main/notebooks/01_hollywood.py', '02_yti': 'https://molab.marimo.io/github/anhtuan25121/TW_FINCH_Group22/blob/main/notebooks/02_yti.py', '03_ablation': 'https://molab.marimo.io/github/anhtuan25121/TW_FINCH_Group22/blob/main/notebooks/03_ablation.py', '04_gesture': 'https://molab.marimo.io/github/anhtuan25121/TW_FINCH_Group22/blob/main/notebooks/04_gesture.py', '05_k_sensitivity': 'https://molab.marimo.io/github/anhtuan25121/TW_FINCH_Group22/blob/main/notebooks/05_k_sensitivity.py'} |
| W&B privacy scan (offline runs) | **PASS** | {"runs": 195, "files_scanned": 538, "pass": true} findings: 0 |
| TeX compilation | **PASS** | Report.pdf compiled with XeLaTeX on Overleaf (team-provided PDF, validated by install_compiled_pdf.py): 16 pages, body ~13.7 |
| Overleaf package | **PASS** | 320986 B; 11 entries; main.tex at root=True; figures 10 (missing []); cite keys 16 (undefined []); unsafe paths []; testzip=None |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean results vs prior evidence | **PASS** | 121 files compared, 121 identical (runtime fields ignored), drift=0, json_diff=0, missing=0 |

Rubric (tự đánh giá, không phải điểm chính thức): Phần A 45% → báo cáo Mục I–IV; Phần B 50% → T06/T07 (tái lập + đối chiếu), T08 (ablation), T09 (tập mới); 5% → W&B (offline, chờ công khai), chất lượng báo cáo/mã.

## Kết quả từ lần chạy đầy đủ trước (giữ lại)

| Kiểm tra | Trạng thái | Bằng chứng |
|---|---|---|
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
| clean run: venv | **PASS** | exit 0, 0.2 min, ended 2026-12-18 11:01:55 |
| clean run: pip_install | **PASS** | exit 0, 2.4 min, ended 2026-12-18 11:04:18 |
| clean run: pip_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:20 |
| clean run: pip_freeze | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:04:21 |
| clean run: pytest | **PASS** | exit 0, 1.2 min, ended 2026-12-18 11:05:32 |
| clean run: marimo_check | **PASS** | exit 0, 0.0 min, ended 2026-12-18 11:05:35 |
| clean run: raw_sha256 | **PASS** | exit 0, 0.1 min, ended 2026-12-18 11:05:42 |
| clean run: cache_data | **PASS** | exit 0, 2.5 min, ended 2026-12-18 11:08:12 |
| clean run: nb_04_gesture | **PASS** | exit 0, 0.3 min, ended 2026-12-18 11:08:30 |
| clean run: nb_02_yti | **PASS** | exit 0, 16.7 min, ended 2026-12-18 11:25:14 |
| clean run: nb_01_hollywood | **PASS** | exit 0, 7.3 min, ended 2026-12-18 11:32:30 |
| clean run: nb_05_k_sensitivity | **PASS** | exit 0, 9.7 min, ended 2026-12-18 11:42:11 |
| clean run: nb_03_ablation | **PASS** | exit 0, 52.1 min, ended 2026-12-18 12:34:16 |
| clean run: collect | **PASS** | exit 0, 0.0 min, ended 2026-12-18 12:34:17 |
| clean run complete | **PASS** | all steps present |
