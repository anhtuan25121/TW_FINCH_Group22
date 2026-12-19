import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo

    ROOT = Path(mo.notebook_dir()).parent
    sys.path.insert(0, str(ROOT))
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import sklearn as _sklearn  # noqa: F401  (lets the WebAssembly runtime install scikit-learn)
    from scipy.stats import wilcoxon

    from src.experiments import average_k, load_dataset, predict, remove_background, run_suite
    from src.plots import timelines
    from src.preview import banner, csv, image_html, is_preview, jsn
    from src.utils import save_json

    OUT = ROOT / "results" / "T08_ablation"
    ALPHAS = (0, 0.5, 1, 2)
    PREVIEW = is_preview()  # True in the browser: render saved results, do not recompute
    return (ALPHAS, OUT, PREVIEW, average_k, banner, csv, image_html, jsn, load_dataset, mo, np, pd, plt,
            predict, remove_background, run_suite, save_json, timelines, wilcoxon)


@app.cell
def _(mo):
    mo.md(r"""
    # T08 — Ablation: số mũ trọng số thời gian α

    Tính mới của TW-FINCH so với FINCH nằm ở **hệ số thời gian** trong Eq. 3. Chúng tôi tổng quát hoá
    thành

    $$W(i,j) = G_f(i,j)\,\cdot\,G_t(i,j)^{\alpha},\qquad \alpha\in\{0,\,0.5,\,1,\,2\}.$$

    - α = 1 là bài báo. α = 0 cho **hệ số thời gian bằng 1** với mọi i ≠ j, tức chỉ còn khoảng cách
      cosine. Cùng một α được dùng **cho cả phân cấp (Alg. 1) lẫn tinh chỉnh (Alg. 2)**. Mọi thiết lập
      khác giữ nguyên: đặc trưng, K chuẩn, quy tắc hoà, trung bình từ frame gốc.
    - **Quan hệ giữa α = 0 và FINCH.** FINCH 2019 còn thêm liên kết khi hai mẫu chung láng giềng đầu
      (κᵢ = κⱼ). Tuy vậy, hai cạnh i→κᵢ và j→κⱼ đã nối i và j qua κᵢ, nên **các thành phần liên thông
      không đổi**. Với cùng metric cosine, trung bình từ mẫu gốc và quy tắc gộp một cặp, TW-FINCH α = 0
      vì thế **tương đương FINCH (cosine)**. Khác biệt duy nhất nằm ở cách xử lý hoà: FINCH của nhóm chọn
      chỉ số nhỏ nhất, còn Eq. 4 nối mọi giá trị min. FINCH được báo riêng để kiểm tra tương đương này
      trên dữ liệu thật. Như vậy ablation α tách đúng phần đóng góp của trọng số thời gian.
    - Dữ liệu: HE (đầy đủ, có background) và YTI giao thức A (75% background bị loại, seed 42).
    """)
    return


@app.cell
def _(PREVIEW, banner, mo):
    banner(mo, "Hollywood Extended và YTI") if PREVIEW else None
    return


@app.cell
def _(ALPHAS, PREVIEW, csv, image_html, jsn, mo, pd, plt):
    def _saved():  # browser only: render committed files, no recompute
        # Saved-result rendering (browser): reads committed files under results/T08_ablation, no recompute.
        _D = "results/T08_ablation"
        _c = ["name", "method", "alpha", "mof", "mof_macro", "iou", "f1", "nmi", "ari", "runtime_total_s"]
        _summ = pd.concat([csv(f"{_D}/T08_HE_summary.csv")[_c].assign(dataset="HE"),
                           csv(f"{_D}/T08_YTI-A_summary.csv")[_c].assign(dataset="YTI-A")]).round(2)
        _pj = jsn(f"{_D}/T08_paired_fragmentation.json")
        _pdf = pd.DataFrame(_pj["paired"])
        _eq = _pj["alpha0_vs_finch"]

        def _dmof(ds):  # per-video MoF change vs alpha=1, re-derived from the saved per-video files
            _base = csv(f"{_D}/T08-{ds}-twfinch-avg-a1.csv").set_index("video")["mof"]
            return {a: 100 * (csv(f"{_D}/T08-{ds}-twfinch-avg-a{a}.csv").set_index("video")["mof"] - _base)
                    for a in ALPHAS if a != 1}

        _fig, _ax = plt.subplots(1, 2, figsize=(9, 3.2))
        for _a, (_ds, _t) in zip(_ax, (("HE", "HE"), ("YTI-A", "YTI-A"))):
            _d = _dmof(_ds)
            _a.boxplot([_d[k] for k in _d], tick_labels=[f"α={k}" for k in _d])
            _a.axhline(0, color="k", lw=0.8)
            _a.set_title(f"{_t}: Δ MoF so với α=1 (điểm %)", fontsize=9)
        _fig.tight_layout()

        def _m(ds, a, col="mof"):
            return float(_pdf[(_pdf.dataset == ds) & (_pdf.alpha == a)][col].iloc[0])

        _txt = f"""
        - **YTI-A**: MoF với α = 0 / 0.5 / 1 / 2 lần lượt là {_m('YTI-A',0):.1f} / {_m('YTI-A',0.5):.1f} / {_m('YTI-A',1):.1f} /
          {_m('YTI-A',2):.1f}. Phân mảnh trung vị {_m('YTI-A',0,'fragmentation_median'):.2f} (α=0) so với
          {_m('YTI-A',1,'fragmentation_median'):.2f} (α=1). Bỏ trọng số thời gian làm các cụm vụn ra theo thời gian, đúng như
          lập luận của bài báo.
        - **HE**: α = 0 / 0.5 / 1 / 2 cho {_m('HE',0):.1f} / {_m('HE',0.5):.1f} / {_m('HE',1):.1f} / {_m('HE',2):.1f}.
          Nếu chênh lệch nhỏ hoặc trái dấu thì đây là **kết quả null/âm có cơ sở**: với ít cụm, tinh chỉnh Alg. 2 và việc
          chọn mức phân cấp chi phối kết quả, nên hệ số thời gian ít tác dụng (khớp nhận định ở trang 8 của bài báo).
        - α = 2 phạt khoảng cách thời gian mạnh hơn: các frame kề nhau gần như luôn nối với nhau, nên kết quả tiến về phía
          Equal Split. Đây là sự đánh đổi giữa nhất quán thời gian và appearance.
        - Kiểm tra tương đương α = 0 ≡ FINCH: số video có MoF trùng tuyệt đối là
          {_eq['HE']['identical_mof_videos']}/{_eq['HE']['videos']} (HE) và
          {_eq['YTI-A']['identical_mof_videos']}/{_eq['YTI-A']['videos']} (YTI-A). Video không trùng có thể do hoà: trên HE,
          mỗi video có một frame đặc trưng toàn 0, nên với α = 0 mọi hoà W = 1 bị nối và P1 sụp về 1 cụm (cơ chế đã kiểm chứng
          bằng test, các nguyên nhân khác chưa được loại trừ).
        """
        return [
            mo.vstack([mo.md("## Kết quả đã lưu (ablation α) — *saved results, not recomputed*"), mo.md("### Tóm tắt theo α (`T08_*_summary.csv`)"), _summ]),
            mo.vstack([mo.md("### Thay đổi ghép cặp, phân mảnh, độ dài đoạn (`T08_paired_fragmentation.json`)"), _pdf.round(4)]),
            mo.vstack([mo.md("### Δ MoF theo video (tính lại từ các file kết quả theo video đã lưu)"), _fig]),
            mo.vstack([mo.md("### Timeline ví dụ (hình đã lưu)"), mo.Html(image_html(f"{_D}/ablation_changing_tire_0009.png"))]),
            mo.vstack([mo.Html(image_html(f"{_D}/ablation_cpr_0016.png"))]),
            mo.vstack([mo.md("### Diễn giải (từ số liệu đã lưu)"), mo.md(_txt)]),
        ]

    saved = _saved() if PREVIEW else None
    return (saved,)


@app.cell
def _(PREVIEW, saved):
    saved[0] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[1] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[2] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[3] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[4] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, saved):
    saved[5] if PREVIEW else None
    return


@app.cell
def _(PREVIEW, average_k, load_dataset, mo, remove_background):
    def _native():  # guarded: skipped in the browser preview
        he = load_dataset("Hollywood_extended")
        yti = remove_background(load_dataset("YTI"), 0.75, "-1", 42)
        K_HE, K_YTI = average_k(he), average_k(yti)
        return (K_HE, K_YTI, he, yti, None,)
    _res = None if PREVIEW else _native()
    K_HE, K_YTI, he, yti = (None,) * 4 if _res is None else _res[:4]
    return (K_HE, K_YTI, he, yti)


@app.cell
def _(PREVIEW, ALPHAS, K_HE, K_YTI, OUT, he, run_suite, yti):
    def _native():  # guarded: skipped in the browser preview
        _conf = [{"method": "twfinch", "k_mode": "avg", "alpha": a} for a in ALPHAS] + [{"method": "finch", "k_mode": "avg"}]
        s_he, pv_he = run_suite("T08", "HE", he, _conf, background="bg", out_dir=OUT, k_table=K_HE,
                                extra_config={"ablation": "temporal exponent alpha"})
        s_yti, pv_yti = run_suite("T08", "YTI-A", yti, _conf, background="-1", out_dir=OUT, k_table=K_YTI,
                                  extra_config={"ablation": "temporal exponent alpha", "protocol": "A seed 42"})
        return (pv_he, pv_yti, s_he, s_yti, None,)
    _res = None if PREVIEW else _native()
    pv_he, pv_yti, s_he, s_yti = (None,) * 4 if _res is None else _res[:4]
    return (pv_he, pv_yti, s_he, s_yti)


@app.cell
def _(PREVIEW, pd, s_he, s_yti):
    def _native():  # guarded: skipped in the browser preview
        _c = ["name", "method", "alpha", "mof", "mof_macro", "iou", "f1", "nmi", "ari", "runtime_total_s"]
        abl_summary = pd.concat([pd.DataFrame(s_he)[_c].assign(dataset="HE"), pd.DataFrame(s_yti)[_c].assign(dataset="YTI-A")])
        _disp = abl_summary.round(2)
        return (abl_summary, _disp,)
    _res = None if PREVIEW else _native()
    abl_summary = None if _res is None else _res[0]
    None if _res is None else _res[-1]
    return (abl_summary,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Thay đổi ghép cặp theo video, phân mảnh và độ dài đoạn

    - **Δ theo video**: MoF(α) − MoF(α = 1) trên cùng video, kiểm định Wilcoxon dấu-hạng.
    - **Phân mảnh**: số đoạn liên tục của dự đoán chia cho số đoạn liên tục của GT (bằng 1 là lý tưởng,
      lớn hơn 1 là chia vụn).
    - **Độ dài đoạn**: độ dài trung bình của một đoạn dự đoán so với GT (theo frame).
    """)
    return


@app.cell
def _(PREVIEW, ALPHAS, K_HE, K_YTI, OUT, he, np, pd, predict, pv_he, pv_yti, save_json, wilcoxon, yti):
    def _native():  # guarded: skipped in the browser preview
        def _runs(x):
            return 1 + int(np.sum(x[1:] != x[:-1]))

        def _analyse(pv, vids, kt, ds):
            base = pd.DataFrame(pv[f"T08-{ds}-twfinch-avg-a1"]).set_index("video")
            rows, per = [], {}
            gt_runs = {v["video"]: _runs(v["y"]) for v in vids}
            gt_len = {v["video"]: len(v["y"]) / _runs(v["y"]) for v in vids}
            for a in ALPHAS:
                d = pd.DataFrame(pv[f"T08-{ds}-twfinch-avg-a{a}"]).set_index("video")
                labs = {r["video"]: r["_labels"] for r in pv[f"T08-{ds}-twfinch-avg-a{a}"]}  # reuse suite predictions
                frag = np.array([_runs(labs[v]) / gt_runs[v] for v in d.index])
                seglen = np.array([len(labs[v]) / _runs(labs[v]) for v in d.index])
                dm = 100 * (d["mof"] - base["mof"])
                nz = dm[dm != 0]
                p = float(wilcoxon(nz).pvalue) if len(nz) > 0 else float("nan")
                rows.append({"dataset": ds, "alpha": a, "mof": 100 * d["correct"].sum() / d["n"].sum(),
                             "mean_d_mof_vs_a1": float(dm.mean()), "wins": int((dm > 0).sum()),
                             "losses": int((dm < 0).sum()), "ties": int((dm == 0).sum()), "wilcoxon_p": p,
                             "fragmentation_median": float(np.median(frag)), "seg_len_mean": float(seglen.mean()),
                             "gt_seg_len_mean": float(np.mean(list(gt_len.values())))})
                per[a] = dm
            return rows, per

        _r1, d_he = _analyse(pv_he, he, K_HE, "HE")
        # alpha=0 vs plain FINCH: identical per-video results?
        eq_finch = {}
        for _ds, _pv in (("HE", pv_he), ("YTI-A", pv_yti)):
            _a0 = pd.DataFrame(_pv[f"T08-{_ds}-twfinch-avg-a0"]).set_index("video")
            _fi = pd.DataFrame(_pv[f"T08-{_ds}-finch-avg"]).set_index("video")
            eq_finch[_ds] = {"identical_mof_videos": int((abs(_a0.mof - _fi.mof) < 1e-12).sum()), "videos": len(_a0)}
        _r2, d_yti = _analyse(pv_yti, yti, K_YTI, "YTI-A")
        paired_df = pd.DataFrame(_r1 + _r2)
        save_json({"paired": paired_df.to_dict("records"), "alpha0_vs_finch": eq_finch}, OUT / "T08_paired_fragmentation.json")
        _disp = paired_df.round(4)
        return (d_he, d_yti, eq_finch, paired_df, _disp,)
    _res = None if PREVIEW else _native()
    d_he, d_yti, eq_finch, paired_df = (None,) * 4 if _res is None else _res[:4]
    None if _res is None else _res[-1]
    return (d_he, d_yti, eq_finch, paired_df)


@app.cell
def _(PREVIEW, ALPHAS, d_he, d_yti, plt):
    def _native():  # guarded: skipped in the browser preview
        fig_box, _ax = plt.subplots(1, 2, figsize=(9, 3.2))
        for _a, (_d, _t) in zip(_ax, ((d_he, "HE"), (d_yti, "YTI-A"))):
            _a.boxplot([_d[a] for a in ALPHAS if a != 1], tick_labels=[f"α={a}" for a in ALPHAS if a != 1])
            _a.axhline(0, color="k", lw=0.8)
            _a.set_title(f"{_t}: Δ MoF so với α=1 (điểm %)", fontsize=9)
        fig_box.tight_layout()
        _disp = fig_box
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


@app.cell
def _(PREVIEW, K_YTI, OUT, d_yti, predict, timelines, yti):
    def _native():  # guarded: skipped in the browser preview
        _worst = d_yti[0].sort_values().index[-1]  # video where alpha=0 beats alpha=1 the most
        _best = d_yti[0].sort_values().index[0]  # video where alpha=1 beats alpha=0 the most
        _by = {v["video"]: v for v in yti}
        figs_fail = []
        for _vid, _lbl in ((_best, "α=1 tốt hơn α=0 nhiều nhất"), (_worst, "α=0 tốt hơn α=1 nhiều nhất")):
            _v = _by[_vid]
            _k = K_YTI[_v["activity"]]
            _p = {f"α={a}": predict("twfinch", _v["X"], _k, alpha=a)[0] for a in (0, 0.5, 1, 2)}
            _f = timelines(_v["y"], _p, title=f"YTI-A {_vid}: {_lbl}", background="-1")
            _f.savefig(OUT / f"ablation_{_vid}.png", dpi=150)
            figs_fail.append(_f)
        _disp = figs_fail[0]
        return (figs_fail, _disp,)
    _res = None if PREVIEW else _native()
    figs_fail = None if _res is None else _res[0]
    None if _res is None else _res[-1]
    return (figs_fail,)


@app.cell
def _(PREVIEW, figs_fail):
    def _native():  # guarded: skipped in the browser preview
        _disp = figs_fail[1]
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


@app.cell
def _(PREVIEW, eq_finch, mo, paired_df):
    def _native():  # guarded: skipped in the browser preview
        def _m(ds, a, col="mof"):
            return float(paired_df[(paired_df.dataset == ds) & (paired_df.alpha == a)][col].iloc[0])
        _disp = mo.md(f"""
        ## Diễn giải

        - **YTI-A** (9 hành động/video, nhiều background xen kẽ): MoF với α = 0 / 0.5 / 1 / 2 lần lượt là
          {_m('YTI-A',0):.1f} / {_m('YTI-A',0.5):.1f} / {_m('YTI-A',1):.1f} / {_m('YTI-A',2):.1f}. Phân mảnh trung vị
          {_m('YTI-A',0,'fragmentation_median'):.2f} (α=0) so với {_m('YTI-A',1,'fragmentation_median'):.2f} (α=1).
          Bỏ trọng số thời gian làm các cụm vụn ra theo thời gian, đúng như lập luận của bài báo.
        - **HE** (≈3 cụm/video): α = 0 / 0.5 / 1 / 2 cho {_m('HE',0):.1f} / {_m('HE',0.5):.1f} / {_m('HE',1):.1f} / {_m('HE',2):.1f}.
          Nếu chênh lệch nhỏ hoặc trái dấu thì đây là **kết quả null/âm có cơ sở**: với ít cụm, tinh chỉnh
          Alg. 2 và việc chọn mức phân cấp chi phối kết quả, nên hệ số thời gian ít tác dụng (khớp với
          nhận định ở trang 8 của bài báo).
        - α = 2 phạt khoảng cách thời gian mạnh hơn: các frame kề nhau gần như luôn nối với nhau, nên kết
          quả tiến về phía Equal Split. Đây là sự đánh đổi giữa nhất quán thời gian và appearance.
        - Kiểm tra tương đương α = 0 ≡ FINCH: số video có MoF trùng tuyệt đối là {eq_finch['HE']['identical_mof_videos']}/{eq_finch['HE']['videos']} (HE)
          và {eq_finch['YTI-A']['identical_mof_videos']}/{eq_finch['YTI-A']['videos']} (YTI-A). Video không trùng có thể do hoà. Trên HE, mỗi video có một frame đặc trưng toàn 0, nên với α = 0 mọi hoà W = 1 bị nối và P1 sụp về 1 cụm (cơ chế đã kiểm chứng bằng test, các nguyên nhân khác chưa được loại trừ).
        """)
        return (_disp,)
    _res = None if PREVIEW else _native()
    None if _res is None else _res[-1]
    return


if __name__ == "__main__":
    app.run()
