"""Report content (Vietnamese) for the TW-FINCH reproduction. Numbers are read from results/."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REFS = {
    "twfinch": "M. S. Sarfraz, N. Murray, V. Sharma, A. Diba, L. Van Gool, and R. Stiefelhagen, “Temporally-weighted hierarchical clustering for unsupervised action segmentation,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2021, pp. 11225–11234.",
    "finch": "M. S. Sarfraz, V. Sharma, and R. Stiefelhagen, “Efficient parameter-free clustering using first neighbor relations,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2019, pp. 8934–8943.",
    "cte": "A. Kukleva, H. Kuehne, F. Sener, and J. Gall, “Unsupervised learning of action classes with continuous temporal embedding,” in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2019, pp. 12066–12074.",
    "mallow": "F. Sener and A. Yao, “Unsupervised learning and segmentation of complex activities from video,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2018, pp. 8368–8376.",
    "alayrac": "J.-B. Alayrac, P. Bojanowski, N. Agrawal, J. Sivic, I. Laptev, and S. Lacoste-Julien, “Unsupervised learning from narrated instruction videos,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 4575–4583.",
    "bojanowski": "P. Bojanowski, R. Lajugie, F. Bach, I. Laptev, J. Ponce, C. Schmid, and J. Sivic, “Weakly supervised action labeling in videos under ordering constraints,” in *Proc. European Conf. Computer Vision (ECCV)*, 2014, pp. 628–643.",
    "kmeans": "J. MacQueen, “Some methods for classification and analysis of multivariate observations,” in *Proc. 5th Berkeley Symp. Mathematical Statistics and Probability*, vol. 1, 1967, pp. 281–297.",
    "luxburg": "U. von Luxburg, “A tutorial on spectral clustering,” *Statistics and Computing*, vol. 17, no. 4, pp. 395–416, 2007.",
    "kuhn": "H. W. Kuhn, “The Hungarian method for the assignment problem,” *Naval Research Logistics Quarterly*, vol. 2, no. 1–2, pp. 83–97, 1955.",
    "vinh": "N. X. Vinh, J. Epps, and J. Bailey, “Information theoretic measures for clusterings comparison: Variants, properties, normalization and correction for chance,” *J. Machine Learning Research*, vol. 11, pp. 2837–2854, 2010.",
    "hubert": "L. Hubert and P. Arabie, “Comparing partitions,” *J. Classification*, vol. 2, no. 1, pp. 193–218, 1985.",
    "idt": "H. Wang and C. Schmid, “Action recognition with improved trajectories,” in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2013, pp. 3551–3558.",
    "cdfl": "J. Li, P. Lei, and S. Todorovic, “Weakly supervised energy-based learning for action segmentation,” in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2019, pp. 6243–6251.",
    "madeo": "R. C. B. Madeo, C. A. M. Lima, and S. M. Peres, “Gesture unit segmentation using support vector machines: Segmenting gestures from rest positions,” in *Proc. 28th Annual ACM Symp. Applied Computing (SAC)*, 2013, pp. 46–52.",
    "wagner": "P. K. Wagner, S. M. Peres, R. C. B. Madeo, C. A. M. Lima, and F. A. Freitas, “Gesture unit segmentation using spatial-temporal information and machine learning,” in *Proc. 27th Int. Florida Artificial Intelligence Research Society Conf. (FLAIRS)*, 2014, pp. 101–106.",
    "sklearn": "F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *J. Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.",
}


# --------------------------------------------------------------------------- helpers
def f(x, nd=1):
    """Format a number or N/A."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    return f"{x:.{nd}f}"


def summ(exp_dir, name):
    """Load a summary CSV as DataFrame indexed by run name."""
    return pd.read_csv(RES / exp_dir / name).set_index("name")


def pv(exp_dir, run):
    """Per-video CSV of one run."""
    return pd.read_csv(RES / exp_dir / f"{run}.csv")


def js(exp_dir, name):
    """Load a results JSON."""
    return json.loads((RES / exp_dir / name).read_text(encoding="utf-8"))


def same_metric_videos(exp_dir, a, b):
    """Number of videos with identical per-video MoF and IoU in two runs."""
    x, y = pv(exp_dir, a).set_index("video"), pv(exp_dir, b).set_index("video")
    return int(((x.mof - y.mof).abs() < 1e-12).mul((x.iou - y.iou).abs() < 1e-12).sum()), len(x)


def copy(src: Path, name: str) -> Path:
    """Copy a result figure into report/figures."""
    FIG.mkdir(parents=True, exist_ok=True)
    dst = FIG / name
    shutil.copyfile(src, dst)
    return dst


# --------------------------------------------------------------------------- original figures
def fig_pipeline(path: Path):
    """Original pipeline diagram drawn by the team."""
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.2); ax.axis("off")
    boxes = [(0.1, "Video\n$X\\in\\mathbb{R}^{N\\times d}$\n$t=1..N$"), (1.75, "Eq.1–3\n$W=G_f\\cdot G_t$\n(khối hàng)"),
             (3.4, "Eq.4: 1-NN\nđối xứng hoá\n→ TPLT $P_1$"), (5.05, "Alg.1: trung bình\n$\\bar x,\\bar t$ từ frame gốc\n→ $P_2,P_3,\\ldots$"),
             (6.7, "Chọn mức nhỏ nhất\ncó ≥ K cụm"), (8.35, "Alg.2: gộp 1 cặp\nW nhỏ nhất/bước\n→ K hành động")]
    for x, t in boxes:
        ax.add_patch(plt.Rectangle((x, 0.45), 1.5, 1.3, fc="#EAF1FB", ec="#4C72B0", lw=1.1))
        ax.text(x + 0.75, 1.1, t, ha="center", va="center", fontsize=7)
    for x, _ in boxes[:-1]:
        ax.annotate("", xy=(x + 1.68, 1.1), xytext=(x + 1.52, 1.1), arrowprops=dict(arrowstyle="->", lw=1))
    ax.text(5.8, 0.18, "lặp đến khi một lượt cho 1 cụm (lượt đó bị bỏ)", ha="center", fontsize=6.5, style="italic")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_worked(path: Path):
    """Worked example: W matrix of 6 frames and the resulting 1-NN links."""
    from src.model import tw_distance_dense, tw_finch_hierarchy

    X = np.array([[1.0, 0.1], [1.0, 0.0], [0.1, 1.0], [0.0, 1.0], [1.0, 0.05], [0.95, 0.1]])
    W = tw_distance_dense(X, np.arange(1, 7), 6)
    parts, counts = tw_finch_hierarchy(X)
    Wm = W.copy(); np.fill_diagonal(Wm, np.nan)
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    im = ax.imshow(Wm, cmap="viridis_r")
    for i in range(6):
        j = int(np.nanargmin(Wm[i]))
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=1.6))
        for k in range(6):
            if i != k:
                ax.text(k, i, f"{W[i, k]:.3f}", ha="center", va="center", fontsize=5.5, color="white" if W[i, k] < 0.2 else "black")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels([f"f{i+1}" for i in range(6)], fontsize=7); ax.set_yticklabels([f"f{i+1}" for i in range(6)], fontsize=7)
    ax.set_title("W(i,j) (đỏ = 1-NN của hàng)", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return X, W, parts, counts


def fig_ablation(path: Path):
    """Ablation: MoF vs alpha on HE and YTI-A from the summary CSVs."""
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for ds, c in (("HE", "#4C72B0"), ("YTI-A", "#DD8452")):
        s = summ("T08_ablation", f"T08_{ds}_summary.csv")
        s = s[s.method == "twfinch"].sort_values("alpha")
        ax.plot(s.alpha, s.mof, "o-", color=c, label=f"{ds} (TW-FINCH)")
        fi = s.iloc[0] if False else summ("T08_ablation", f"T08_{ds}_summary.csv").loc[f"T08-{ds}-finch-avg"]
        ax.axhline(fi.mof, color=c, ls=":", lw=1)
    ax.set_xlabel("α (số mũ thời gian)", fontsize=8); ax.set_ylabel("MoF (%)", fontsize=8)
    ax.set_xticks([0, 0.5, 1, 2]); ax.tick_params(labelsize=7); ax.legend(fontsize=6.5)
    ax.set_title("Ablation α (chấm: FINCH)", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=220); plt.close(fig)


def fig_confusion(path: Path):
    """Gesture confusion (row-normalised) for TW-FINCH and K-Means."""
    d = js("T09_gesture", "T09_boundary_confusion.json")
    ph = d["phases"]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for ax, m in zip(axs, ("twfinch", "kmeans")):
        c = np.array(d["confusion"][m], dtype=float)
        n = c / c.sum(axis=1, keepdims=True)
        ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(n.shape[0]):
            for j in range(n.shape[1]):
                ax.text(j, i, f"{n[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
        ax.set_xticks(range(len(ph))); ax.set_xticklabels([p[:4] for p in ph], fontsize=6)
        ax.set_yticks(range(5)); ax.set_yticklabels(ph[:5], fontsize=6)
        ax.set_title({"twfinch": "TW-FINCH", "kmeans": "K-Means (seed 42)"}[m], fontsize=7.5)
    fig.tight_layout(); fig.savefig(path, dpi=220); plt.close(fig)


# --------------------------------------------------------------------------- build
def build():
    """Assemble (meta, blocks, refs)."""
    FIG.mkdir(parents=True, exist_ok=True)
    fig_pipeline(FIG / "pipeline.png")
    Xw, Ww, parts_w, counts_w = fig_worked(FIG / "worked.png")
    fig_ablation(FIG / "ablation.png")
    fig_confusion(FIG / "gesture_confusion.png")

    # ---------- numbers
    he = summ("T06_hollywood", "T06_HE_summary.csv")
    rhe = pd.read_csv(RES / "T06_hollywood" / "T06_reconciliation.csv")
    agree_he = js("T06_hollywood", "T06_author_agreement.json")
    pair_he = js("T06_hollywood", "T06_paired_tw_vs_finch.json")["paired"]
    def t15(n):
        return json.loads((RES / "T15_reconciliation" / n).read_text(encoding="utf-8"))
    den, dvg, tie15 = t15("yti_denominators.json"), t15("divergence.json"), t15("ties.json")
    pe = pd.read_csv(RES / "T08C_paired_effects" / "paired_effects.csv")

    def PE(ds, A, B, m="mof"):
        return pe[(pe.dataset == ds) & (pe.A == A) & (pe.B == B) & (pe.metric == m)].iloc[0]

    def pe_row(ds, A, B, m, lab):
        r = PE(ds, A, B, m)
        pv = r.wilcoxon_p
        return [ds, lab, str(int(r.n_videos)), f(r.mean_diff_pp, 2), f"[{f(r.ci95_lo, 2)}; {f(r.ci95_hi, 2)}]",
                "N/A" if pd.isna(pv) else f"{pv:.2g}", f"{int(r.wins)}/{int(r.losses)}/{int(r.ties)}", "có" if r.ci_inside_pm1pp else "không"]
    pe_rows = [pe_row("HE", "TW-FINCH (avg K)", "FINCH (avg K)", m, f"TW−FINCH, {m.upper()}") for m in ("mof", "iou", "nmi", "ari")]
    pe_rows += [pe_row("YTI-A", "TW-FINCH (avg K)", "FINCH (avg K)", m, f"TW−FINCH, {m.upper()}") for m in ("mof", "iou", "nmi", "ari")]
    pe_rows += [pe_row("YTI-B", "TW-FINCH (avg K)", "FINCH (avg K)", m, f"TW−FINCH, {m.upper()}") for m in ("mof", "nmi")]
    pe_rows += [pe_row("Gesture", "TW-FINCH (avg K)", "FINCH (avg K)", "mof", "TW−FINCH, MOF")]
    pe_rows += [pe_row("HE", "TW-FINCH (K=gt)", "TW-FINCH (avg K)", "mof", "K = gt − K chuẩn, MOF"), pe_row("YTI-A", "TW-FINCH (K=gt)", "TW-FINCH (avg K)", "mof", "K = gt − K chuẩn, MOF")]
    pe_rows += [pe_row(d_, f"alpha={a_}", "alpha=1 (paper)", "mof", f"α = {a_} − α = 1, MOF") for d_ in ("HE", "YTI-A") for a_ in ("0", "0.5", "2")]
    pe_rows += [pe_row("HE", "TW-FINCH ours", "TW-FINCH author code", "mof", "của nhóm − mã tác giả, MOF"), pe_row("Gesture", "TW-FINCH ours", "TW-FINCH author code", "mof", "của nhóm − mã tác giả, MOF")]
    den_rows = [[k.replace("/", " · "), str(v["rows"]), str(v["frames"]), f(v["mof_frame_weighted"], 2), f(v["mof_macro"], 2)] for k, v in den["protocol_denominators"].items()]
    pair_by = js("T06_hollywood", "T06_paired_tw_vs_finch.json")["by_n_gt"]
    ya = summ("T07_yti", "T07_YTI-A_summary.csv")
    yb = summ("T07_yti", "T07_YTI-B_summary.csv")
    ry = pd.read_csv(RES / "T07_yti" / "T07_reconciliation.csv")
    yc = js("T07_yti", "T07_protocolC_and_seeds.json")
    yas = js("T07_yti", "T07_author_style_metrics.json")
    ab = js("T08_ablation", "T08_paired_fragmentation.json")
    abp = pd.DataFrame(ab["paired"])
    g = summ("T09_gesture", "T09_GES_summary.csv")
    gb = pd.DataFrame(js("T09_gesture", "T09_boundary_confusion.json")["boundary"]).groupby("method").mean(numeric_only=True)

    def H(run, col="mof"):
        return float(he.loc[run, col])

    def KM(df, prefix, col="mof"):
        r = df[[i.startswith(prefix) for i in df.index]][col]
        return float(r.mean()), float(r.std(ddof=0))

    def AB(ds, a, col):
        return float(abp[(abp.dataset == ds) & (abp.alpha == a)][col].iloc[0])

    same_y_avg = same_metric_videos("T07_yti", "T07-YTI-A-twfinch-avg", "T07-YTI-A-twfinch-author-avg")
    same_y_gt = same_metric_videos("T07_yti", "T07-YTI-A-twfinch-gt", "T07-YTI-A-twfinch-author-gt")
    same_he_gt = same_metric_videos("T06_hollywood", "T06-HE-twfinch-gt", "T06-HE-twfinch-author-gt")
    same_g = same_metric_videos("T09_gesture", "T09-GES-twfinch-avg", "T09-GES-twfinch-author-avg")
    km_he = KM(he, "T06-HE-kmeans")
    km_ya = KM(ya, "T07-YTI-A-kmeans")
    km_g = KM(g, "T09-GES-kmeans")

    for src, dst in ((RES / "T06_hollywood", "he_tl"), (RES / "T07_yti", "yti_tl"), (RES / "T09_gesture", "ges_tl")):
        pass
    _tw = pv("T06_hollywood", "T06-HE-twfinch-avg").set_index("video").mof
    _fi = pv("T06_hollywood", "T06-HE-finch-avg").set_index("video").mof
    _d = _tw - _fi
    he_lose, he_win = _d.idxmin(), _d.idxmax()
    copy(RES / "T06_hollywood" / f"timeline_{he_lose}.png", "he_timeline_lose.png")
    copy(RES / "T06_hollywood" / f"timeline_{he_win}.png", "he_timeline_win.png")
    yti_tl = RES / "T07_yti" / "timeline_changing_tire_0023.png"
    copy(yti_tl, "yti_timeline.png")
    copy(RES / "T09_gesture" / "timeline_a1.png", "gesture_timeline.png")
    _y0 = pv("T08_ablation", "T08-YTI-A-twfinch-avg-a0").set_index("video").mof
    _y1 = pv("T08_ablation", "T08-YTI-A-twfinch-avg-a1").set_index("video").mof
    _dy = _y0 - _y1
    abl_a1_better, abl_a0_better = _dy.idxmin(), _dy.idxmax()
    copy(RES / "T08_ablation" / f"ablation_{abl_a1_better}.png", "abl_a1_better.png")
    copy(RES / "T08_ablation" / f"ablation_{abl_a0_better}.png", "abl_a0_better.png")

    ks = pd.DataFrame(js("T08B_k_sensitivity", "T08B_ksens.json"))
    hs = pd.DataFrame(js("T08B_k_sensitivity", "T08B_hierarchy_stats.json")).set_index("dataset")
    _kp = ks.pivot_table(index=["dataset", "k_offset"], columns="method", values="mof")
    ks_rows = [[("YTI-A (δ = K − K chuẩn)" if ds_ == "YTI-A" else "HE (K)"), f"{off_:+d}" if ds_ == "YTI-A" else str(off_), f(_kp.loc[(ds_, off_), "twfinch"]), f(_kp.loc[(ds_, off_), "finch"]), f(_kp.loc[(ds_, off_), "twfinch"] - _kp.loc[(ds_, off_), "finch"], 2)]
               for ds_, off_ in _kp.index]
    hier_rows = [[ds_, str(int(r_.videos)), f(r_.N_mean, 0), f(r_.P1_mean, 0), f(r_.P1_over_N, 2), f(r_.levels_mean, 2), str(int(r_.levels_max)), f"{int(r_.halving_ok)}/{int(r_.videos)}", f"{int(r_.levels_le_log2N)}/{int(r_.videos)}"] for ds_, r_ in hs.iterrows()]

    lag = pd.DataFrame(js("T08B_k_sensitivity", "T08B_lag_stats.json"))
    lag_rows = [[r_.dataset, f"{r_.alpha:g}", str(int(r_.edges)), f(100 * r_.frac_lag1, 1), f(100 * r_.frac_lag_le5, 1), f(r_.median_lag, 0)] for r_ in lag.itertuples()]
    _l1 = lag[lag.alpha == 1]
    lag1_min = float(_l1.frac_lag1.min())
    # per-activity YTI (frame-weighted MoF) and runtime
    def _act(run):
        d = pv("T07_yti", run)
        g_ = d.groupby("activity")[["correct", "n"]].sum()
        return 100 * g_.correct / g_.n, d.groupby("activity").size()
    _a_tw, _a_cnt = _act("T07-YTI-A-twfinch-avg")
    _a_fi, _ = _act("T07-YTI-A-finch-avg")
    _a_km, _ = _act("T07-YTI-A-kmeans-avg-s42")
    _a_es, _ = _act("T07-YTI-A-equal_split-avg")
    act_rows = [[a, str(int(_a_cnt[a])), f(_a_es[a]), f(_a_km[a]), f(_a_fi[a]), f(_a_tw[a])] for a in _a_tw.index]
    rt = json.loads((RES / "runtime.json").read_text(encoding="utf-8"))["rows"]
    rt_rows = []
    for ds_, lab_ in (("Hollywood_extended", "HE (150 video đầu)"), ("YTI", "YTI (149 video, đủ độ dài)"), ("gesture", "Gesture (7 chuỗi)")):
        r_ = {x["method"]: x for x in rt if x["dataset"] == ds_}
        rt_rows.append([lab_, f"{r_['twfinch']['frames']/r_['twfinch']['videos']:.0f}"] + [f"{1000*r_[m]['mean_s_per_video']:.1f}" for m in ("equal_split", "kmeans", "finch", "twfinch")])
    he_tw_ms = 1000 * [x for x in rt if x["dataset"] == "Hollywood_extended" and x["method"] == "twfinch"][0]["mean_s_per_video"]
    import subprocess as _sp
    _cnt = {}
    for _line in _sp.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines():
        if "::" in _line:
            _f = _line.split("::")[0].replace("tests/", "").replace("tests\\", "")
            _cnt[_f] = _cnt.get(_f, 0) + 1

    meta = {
        "title": "Tái lập TW-FINCH: phân cụm phân cấp có trọng số thời gian cho phân đoạn hành động không giám sát",
        "title_plain": "Tai lap TW-FINCH (CSC14004)",
        "authors": [("Nguyễn Hồng Phúc (22127333)", "Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM"),
                    ("Nguyễn Anh Tuấn (19127615)", "Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM")],
    }

    abstract = (
        "Phân đoạn hành động (action segmentation) gán cho mỗi frame của một video dài chưa cắt một nhãn hành động, chẳng hạn chuỗi \"lấy cốc → múc bột → rót sữa → khuấy\" khi pha cà phê. "
        "Các phương pháp có giám sát cần nhãn mức frame rất tốn kém. TW-FINCH (Sarfraz và cộng sự, CVPR 2021) [@twfinch] đề xuất giải bài toán *không cần huấn luyện*: mỗi video được biểu diễn bằng đồ thị láng giềng gần nhất thứ nhất (1-NN), trong đó khoảng cách cosine giữa hai frame được nhân với khoảng cách thời gian chuẩn hoá. Các thành phần liên thông được gộp đệ quy thành một phân cấp, rồi tinh chỉnh từng bước tới K hành động. "
        f"Nhóm cài đặt lại thuật toán **chỉ từ bài báo**, khoá giao thức và băm mã trước khi chạy mã tác giả như hộp đen. Bản cài đặt độc lập cho phân hoạch **trùng hoàn toàn** với mã tác giả trên {agree_he['identical_partitions_avgK']}/{agree_he['videos']} video Hollywood Extended (HE). "
        f"Trên HE (Table 7), TW-FINCH đạt MoF {f(H('T06-HE-twfinch-avg'))}% và IoU {f(H('T06-HE-twfinch-avg','iou'))}% (bài báo 55.0/35.0). Khi dùng định nghĩa metric của driver tác giả, các con số trở thành {f(agree_he['author_style_metrics_ours_avgK']['mof_a'])}/{f(agree_he['author_style_metrics_ours_avgK']['iou_a'])}. Với TW-FINCH trên HE, sai lệch so với bài báo vì vậy chủ yếu đến từ cách tổng hợp metric chứ không từ thuật toán (nhóm chưa kiểm tra điều này cho các baseline). "
        f"Trên YTI (Table 4) theo giao thức loại 75% background trước khi phân cụm, MoF là {f(float(ya.loc['T07-YTI-A-twfinch-avg','mof']))}% (bài báo 56.7). Giữ toàn bộ background cho {f(float(yb.loc['T07-YTI-B-twfinch-avg','mof']))}% (bài báo 43.4). "
        f"Ablation số mũ thời gian α cho thấy trọng số thời gian cải thiện MoF trên YTI-A (α=0: {f(AB('YTI-A',0,'mof'))}%, α=1: {f(AB('YTI-A',1,'mof'))}%, α=0.5: {f(AB('YTI-A',0.5,'mof'))}%) và trên HE (α=0: {f(AB('HE',0,'mof'))}%, α=1: {f(AB('HE',1,'mof'))}%), nhưng trên HE khác biệt bị lẫn với hiệu ứng frame đặc trưng toàn 0. Nhóm còn chỉ ra α=0 tương đương FINCH khi không có hoà. "
        f"Trên tập mới UCI Gesture Phase Segmentation, TW-FINCH ({f(float(g.loc['T09-GES-twfinch-avg','mof']))}%) thua K-Means ({f(km_g[0])}%), vì các pha cử chỉ lặp lại nhiều lần, trái với giả định mỗi hành động là một khối thời gian liền.")

    B = [("abstract", abstract),
         ("keywords", "phân đoạn hành động, phân cụm phân cấp, đồ thị 1-NN, trọng số thời gian, FINCH, tái lập thực nghiệm")]

    # ---------------- I
    B += [("h1", "Giới thiệu"),
          ("p", "Hãy hình dung một video 1 phút quay cảnh một người pha cà phê sữa trong bếp. Hệ thống hiểu video cần biết frame nào là \"lấy cốc\", frame nào là \"múc bột\", \"rót sữa\" hay \"khuấy\", và frame nào không thuộc hành động nào (background). Đây là bài toán **phân đoạn hành động theo thời gian** (temporal action segmentation). Nó khó hơn nhận dạng hành động trên clip đã cắt sẵn, vì video dài, chưa cắt, chứa nhiều đoạn background, và mỗi người thực hiện các bước với độ dài và thứ tự khác nhau [@twfinch]. Ví dụ thật trong dữ liệu của nhóm: video HE `0993.all` có 1203 frame, chỉ gồm hai nhãn (background và một hành động trong phim), còn video YTI `changing_tire_0023` (thay lốp xe) có khoảng 9 bước xen kẽ background."),
          ("p", "Hướng có giám sát cần nhãn mức frame rất tốn công. Hướng giám sát yếu cần transcript (danh sách và thứ tự hành động), ví dụ CDFL [@cdfl]. Hướng không giám sát trước đây như Mallow [@mallow] và CTE [@cte] vẫn phải *huấn luyện* trên video của cùng activity, rồi giải mã bằng mô hình thứ tự (Mallows, GMM + Viterbi). Nhận định chính của TW-FINCH [@twfinch] là: nếu đặc trưng frame đủ tốt, ranh giới hành động có thể tìm bằng **phân cụm thuần tuý** trên từng video, miễn là phép phân cụm tôn trọng tính liên tục thời gian."),
          ("h2", "Đóng góp của tác giả"),
          ("ul", ["*Lý thuyết/khái niệm:* xem phân đoạn hành động là bài toán gom nhóm, và chỉ ra rằng đồ thị 1-NN với cạnh được điều biến bởi thời gian (Eq. 1–4 của [@twfinch]) đủ để tạo các cụm nhất quán cả về ngữ nghĩa lẫn thời gian, không cần ngưỡng hay cắt đồ thị.",
                  "*Kỹ thuật:* chuyển FINCH [@finch] thành TW-FINCH. Phân cấp tính lại trung bình đặc trưng *và* trung bình thời gian của cụm ở mỗi mức (Algorithm 1). Thủ tục tinh chỉnh gộp đúng một cặp mỗi bước để đạt đúng K hành động (Algorithm 2). Phương pháp không cần huấn luyện.",
                  "*Thực nghiệm:* thiết lập các baseline không giám sát mạnh (Equal Split, K-Means, FINCH), rồi báo cáo kết quả trên 5 tập (Breakfast, YTI, 50Salads, MPII, HE). Bài báo tuyên bố TW-FINCH vượt các phương pháp không giám sát có huấn luyện, với thời gian chạy khoảng 0.16 s/video."]),
          ("h2", "Đóng góp của bản tái lập này"),
          ("ul", ["Cài đặt độc lập từ bài báo (src/model.py), có kiểm thử với bản brute-force trên đầu vào nhỏ, bản tính theo khối so với bản dày, và các trường hợp biên. Mã được băm và khoá (docs/FREEZE.md) trước khi xem mã tác giả.",
                  f"Đối chiếu hộp đen với mã tác giả trên cùng đầu vào. Phân hoạch trùng trên {agree_he['identical_partitions_avgK']}/{agree_he['videos']} video HE (K chuẩn), {same_he_gt[0]}/{same_he_gt[1]} (K = gt/video) và {same_y_avg[0]}/{same_y_avg[1]} video YTI. Các khác biệt còn lại được giải thích bằng sai số dấu phẩy động.",
                  "Phát hiện và ghi lại các vấn đề giao thức không có trong bài báo: cột chỉ số frame lẫn trong đặc trưng HE, 849/937 video HE lệch độ dài nhãn, YTI chỉ có 149 video, driver Python của tác giả ở HEAD bị lỗi, và cách tính MoF/IoU/F1 của driver khác với cách hiểu thông thường.",
                  "Ablation α tách riêng vai trò của trọng số thời gian, kèm lập luận α = 0 tương đương FINCH khi không có hoà. Thêm thực nghiệm chuyển giao sang dữ liệu khớp xương Kinect."])]

    # ---------------- II
    B += [("h1", "Bối cảnh và các phương pháp tiền nhiệm"),
          ("p", "**FINCH (CVPR 2019)** [@finch]. Đây là tiền nhiệm trực tiếp. Mỗi mẫu được nối với láng giềng gần nhất thứ nhất (và với các mẫu cùng chung láng giềng đó). Thành phần liên thông của đồ thị cho một phân hoạch. Lặp lại trên tâm cụm cho ra một phân cấp nhỏ, gần như không tham số, với chi phí O(N log N) khi dùng tìm kiếm xấp xỉ. Hạn chế đối với video: FINCH coi các frame là tập hợp không thứ tự. Hai frame giống nhau ở đầu và cuối video sẽ bị gộp, dù về mặt hành động chúng có thể khác nhau. Phân đoạn vì thế bị vụn và sai thứ tự. TW-FINCH giữ nguyên bộ khung 1-NN + thành phần liên thông nhưng nhân khoảng cách với thời gian."),
          ("p", "**K-Means** [@kmeans]. Phân cụm trọng tâm, tối thiểu hoá tổng bình phương khoảng cách. Phương pháp nhanh nhưng cần K, phụ thuộc seed, và cũng bỏ qua thời gian. Bài báo cho thấy K-Means trên đặc trưng IDT [@idt] đã đạt mức tương đương các phương pháp có huấn luyện (Table 1 của [@twfinch])."),
          ("p", "**Mallow** [@mallow] và **CTE** [@cte]. Hai phương pháp không giám sát *có huấn luyện*. Mallow xen kẽ giữa mô hình appearance phân biệt và mô hình thứ tự Mallows tổng quát. CTE học embedding có toạ độ thời gian tương đối từ nhãn giả của K-Means, rồi phân cụm lại và giải mã bằng GMM + Viterbi. Cả hai cần biết activity của video, huấn luyện trên toàn bộ video của activity, và tính Hungarian trên *toàn activity* chứ không theo từng video. Đây là điểm khác giao thức mà bài báo đánh dấu \"*\" trong Table 3–4."),
          ("p", "**Phân cụm phổ** [@luxburg]. Cũng xây đồ thị láng giềng, nhưng phải giải bài toán cắt đồ thị qua phân rã trị riêng với chi phí tới O(N³). TW-FINCH lấy thẳng thành phần liên thông của đồ thị 1-NN, không cần cắt."),
          ("p", "**Vì sao phân cụm là hướng hợp lý?** Table 1 của bài báo [@twfinch] cho thấy phân cụm thuần appearance (K-Means 42.7, FINCH 51.9 MoF trên Breakfast) đã ngang các phương pháp giám sát yếu và không giám sát có huấn luyện. Điều này không có nghĩa phân cụm giải quyết xong bài toán. Nó chỉ cho thấy đặc trưng IDT đủ phân biệt để các frame cùng hành động nằm gần nhau. Thứ còn thiếu là *tính liên tục thời gian*: một hành động chiếm một khoảng liền mạch, trong khi phân cụm appearance coi các frame là tập hợp không thứ tự. TW-FINCH bổ sung đúng ràng buộc đó bằng một thừa số trong khoảng cách, thay vì thêm một mô hình thứ tự phải huấn luyện như Mallow và CTE. Cũng cần nhớ kết quả không giám sát được báo cáo theo ánh xạ Hungarian tối ưu, tức là kịch bản tốt nhất có thể, như bài báo trích lại từ [@cte]."),
          ("p", "**Đánh giá.** Vì nhãn cụm không có nghĩa cố định, kết quả được ánh xạ một-một sang nhãn GT bằng thuật toán Hungarian [@kuhn] rồi tính MoF, IoU, F1. Nhóm bổ sung NMI [@vinh] và ARI [@hubert] theo yêu cầu đồ án."),
          ("table", "So sánh các phương pháp theo mô tả của bài báo [@twfinch]. K của CTE và Mallow là số hành động tối đa của activity, và Hungarian tính trên toàn activity.", ["Phương pháp", "Huấn luyện", "Mô hình thời gian", "Tham số cần có", "Hungarian"], [
              ["K-Means [@kmeans]", "không", "không", "K", "từng video"],
              ["FINCH [@finch]", "không", "không", "K (Alg. 2)", "từng video"],
              ["Mallow [@mallow]", "có", "mô hình thứ tự Mallows", "K, activity", "cả activity"],
              ["CTE [@cte]", "có (embedding)", "nhúng thời gian tương đối + GMM/Viterbi", "K, activity", "cả activity"],
              ["TW-FINCH [@twfinch]", "không", "trọng số G_t trong đồ thị 1-NN", "K (Alg. 2)", "từng video"]], "related")]

    # ---------------- III
    B += [("h1", "Phương pháp TW-FINCH"),
          ("h2", "Ký hiệu"),
          ("p", "Một video có N frame $X = \\{x_1, \\ldots, x_N\\}$, $x_i \\in \\mathbb{R}^d$, nhãn thời gian $t_i = i$. $\\hat x_i = x_i / \\|x_i\\|$ là vector chuẩn hoá L2 (vector 0 giữ nguyên). $P_\\ell$ là phân hoạch thứ ℓ, với $C_\\ell$ cụm. Với cụm c, $\\bar x_c$ và $\\bar t_c$ là trung bình đặc trưng và trung bình thời gian của **các frame gốc** thuộc c. K là số hành động yêu cầu. Hình @fig:pipeline tóm tắt toàn bộ luồng xử lý."),
          ("fig", str(FIG / "pipeline.png"), "Luồng xử lý TW-FINCH do nhóm vẽ lại: đồ thị TW 1-NN, phân cấp bằng thành phần liên thông (Alg. 1), chọn mức và tinh chỉnh tới K (Alg. 2).", "pipeline", "wide"),
          ("h2", "Đồ thị có trọng số thời gian"),
          ("p", "Khoảng cách appearance (Eq. 1 của [@twfinch]) và khoảng cách thời gian (Eq. 2):"),
          ("eq", r"G_f(i,j) = 1 - \langle \hat x_i, \hat x_j \rangle,\qquad G_t(i,j) = \frac{|t_i - t_j|}{N}\quad (i \neq j)", "gf"),
          ("p", "Bài báo đặt giá trị đường chéo bằng 1. Nhóm loại trừ tự liên kết một cách tường minh, vì với đặc trưng có dấu (YTI có giá trị âm), $G_f$ nằm trong [0, 2] chứ không phải [0, 1] như bài báo nói, nên giá trị 1 trên đường chéo không bảo đảm loại được chính nó. Khoảng cách điều biến theo thời gian (Eq. 3):"),
          ("eq", r"W(i,j) = G_f(i,j)\cdot G_t(i,j)^{\alpha},\qquad \alpha = 1\ \mathrm{(bai\ bao)}", "w"),
          ("p", "Số mũ α do nhóm thêm vào để làm ablation. α = 1 là bài báo. Đồ thị 1-NN (Eq. 4) nối mỗi frame với frame có W nhỏ nhất. Theo nghĩa đen của Eq. 4, mọi giá trị hoà chính xác đều được nối:"),
          ("eq", r"G(i,j) = 1 \iff W(i,j) = \min_{j' \neq i} W(i,j'),\qquad G \leftarrow G \vee G^{\top}", "g"),
          ("p", "Các thành phần liên thông của G là các cụm của $P_1$. Không có ngưỡng nào. Nhận xét quan trọng: nhân với thời gian khiến hai frame kề nhau có W rất nhỏ ngay cả khi appearance khác nhiều, nên đồ thị ưu tiên các chuỗi liên tục thời gian. Tuy vậy thuật toán **không** buộc cụm phải liên tục: hai đoạn rời nhau vẫn có thể thuộc cùng một cụm."),
          ("h2", "Phân cấp (Algorithm 1) và tinh chỉnh (Algorithm 2)"),
          ("p", "Ở mỗi mức, mỗi cụm được thay bằng trung bình đặc trưng và trung bình thời gian của mọi frame gốc trong cụm:"),
          ("eq", r"\bar x_c = \frac{1}{|c|}\sum_{i \in c} x_i,\qquad \bar t_c = \frac{1}{|c|}\sum_{i \in c} t_i", "mean"),
          ("p", "Eq. (@eq:gf)–(@eq:g) được áp dụng lại trên $(\\bar x_c, \\bar t_c)$. Thành phần liên thông thu được ánh xạ ngược về frame. Vì chia cho hằng số N không đổi argmin, cách chọn N ở các mức trên không ảnh hưởng kết quả (nhóm dùng số frame gốc)."),
          ("algo", "TW-FINCH (diễn đạt lại Alg. 1–2 của [@twfinch])", [
              "$t \\leftarrow (1,\\ldots,N)$; $P_1$ ← TPLT của Eq. (@eq:g) trên (X, t); $S \\leftarrow [P_1]$",
              "**while** $C_\\ell \\ge 2$ **do**",
              "  tính $\\bar x_c, \\bar t_c$ theo Eq. (@eq:mean); $P_M$ ← TPLT của Eq. (@eq:g) trên tâm",
              "  **if** $P_M$ có 1 cụm **then break** (không thêm)",
              "  $P_{\\ell+1}$ ← ánh xạ $P_M$ về frame; thêm vào S",
              "$P$ ← mức trong S có số cụm nhỏ nhất ≥ K (không có: mỗi frame một cụm)",
              "**while** số cụm của P > K **do**",
              "  tính lại tâm; trong các liên kết 1-NN chọn cặp (i, j) có W nhỏ nhất; gộp i, j",
              "**return** P (đúng K cụm)"]),
          ("p", "**Mệnh đề 1 (dừng).** Với c ≥ 2 nút, mọi nút đều có ít nhất một cạnh, nên mỗi thành phần có ít nhất 2 nút và $C_{\\ell+1} \\le \\lfloor C_\\ell/2 \\rfloor$. Phân cấp vì thế có tối đa $\\lceil \\log_2 N \\rceil$ mức. Ví dụ của bài báo (trang 4, video ≈800 frame: 254 → 67 → 20 → 3) phù hợp với giới hạn này."),
          ("p", "**Mệnh đề 2 (α = 0 tương đương FINCH-cosine).** Khi α = 0, W chỉ còn là khoảng cách cosine. FINCH [@finch] thêm cạnh giữa i và j khi $\\kappa_i = \\kappa_j$. Nhưng i và j đã cùng nối tới $\\kappa_i$, nên tập thành phần liên thông không đổi. Thủ tục trung bình và tinh chỉnh một cặp của hai phương pháp trùng nhau, nên khi **không có hoà**, TW-FINCH α = 0 cho cùng phân hoạch với FINCH (cosine). Với hoà, hai quy tắc khác nhau: Eq. 4 nối mọi giá trị min, còn FINCH của nhóm chọn chỉ số nhỏ nhất. Khẳng định này được kiểm chứng ở Mục V-E: trùng tuyệt đối trên YTI, nhưng không trùng trên HE vì frame đặc trưng toàn 0. Ablation α vì thế tách đóng góp của hệ số thời gian so với tiền nhiệm, với điều kiện không có hoà."),
          ("p", "**Cặp gộp ở Alg. 2.** Dòng 7 của Algorithm 2 trong bài báo nói giữ \"một liên kết đối xứng có W nhỏ nhất\". Cặp có W nhỏ nhất toàn cục luôn là một liên kết 1-NN, nên quy tắc tương đương với argmin W ngoài đường chéo. Hoà được phá theo cặp chỉ số nhỏ nhất."),
          ("p", "**Mệnh đề 3 (ý nghĩa của hệ số thời gian).** Với W = $G_f \\cdot G_t^{\\alpha}$ và frame $j$ cách $i$ một độ trễ $\\Delta = |i-j|$, frame $j$ thắng frame kề $i+1$ (độ trễ 1) trong 1-NN của $i$ khi và chỉ khi $G_f(i,j) < G_f(i,i+1)/\\Delta^{\\alpha}$. Nói cách khác, một frame xa chỉ được nối khi nó giống $i$ hơn frame kề ít nhất $\\Delta^{\\alpha}$ lần. α = 0 bỏ ràng buộc này (chỉ còn appearance), còn α lớn buộc liên kết mang tính địa phương hơn. Mệnh đề suy ra trực tiếp từ định nghĩa. Nó giải thích vì sao trọng số thời gian giảm phân mảnh: nhiễu appearance cục bộ không đủ để phá một liên kết giữa hai frame kề."),
          ("h2", "Ví dụ tính tay"),
          ("p", "Xét 6 frame 2 chiều: f1 = (1, 0.1), f2 = (1, 0), f3 = (0.1, 1), f4 = (0, 1), f5 = (1, 0.05), f6 = (0.95, 0.1), với N = 6. Chẳng hạn $G_f(1,2) = 1 - 1/\\sqrt{1.01}$ = " + f"{Ww[0,1]*6:.5f}" + " và $G_t(1,2) = 1/6$, nên W(1,2) = " + f"{Ww[0,1]:.5f}" + ". Trong khi đó f1 và f6 gần như cùng hướng, $G_f(1,6)$ = " + f"{Ww[0,5]*6/5:.6f}" + ", nhưng cách nhau 5 frame nên W(1,6) = " + f"{Ww[0,5]:.6f}" + ". Hình @fig:worked cho toàn bộ ma trận W và láng giềng 1-NN của từng hàng. "
           f"Thành phần liên thông cho $P_1$ có {counts_w[0]} cụm: " + ", ".join("{" + ",".join(f"f{i+1}" for i in np.nonzero(parts_w[0] == c)[0]) + "}" for c in range(counts_w[0])) + ". "
           f"Phân cấp đầy đủ có số cụm {counts_w}. Nếu yêu cầu K = 2, Alg. 2 xuất phát từ mức nhỏ nhất ≥ 2 và gộp lần lượt các cặp có W nhỏ nhất. Ví dụ này cho thấy trọng số thời gian có thể *hoặc* kéo các frame xa về cùng cụm (khi appearance gần như trùng) *hoặc* ưu tiên frame kề. Ví dụ được dùng trong test đơn vị cùng với một ví dụ 4 frame tính tay hoàn toàn."),
          ("fig", str(FIG / "worked.png"), "Ma trận W của ví dụ 6 frame (Eq. (@eq:w), α = 1). Ô đỏ là láng giềng 1-NN của mỗi hàng (Eq. (@eq:g)).", "worked"),
          ("h2", "Độ phức tạp so với các tiền nhiệm"),
          ("p", "Bước tốn kém nhất là tính W cho N frame: $O(N^2 d)$ thời gian. Nhóm tính theo khối hàng (mặc định 1024 hàng), nên bộ nhớ chỉ là $O(bN)$ cộng O(N) cạnh thưa thay vì $O(N^2)$. Các mức sau có tối đa N/2, N/4, … nút, nên tổng chi phí vẫn là $O(N^2 d)$. Alg. 2 thêm $(C_\\ell - K)$ lần tính $O(C_\\ell^2 d)$, rất nhỏ vì $C_\\ell$ thường chỉ vài chục. Không như FINCH, TW-FINCH không dùng được ANN trên đặc trưng thuần, vì W phụ thuộc cả thời gian. Bảng @tab:complexity tóm tắt so sánh."),
          ("table", "So sánh độ phức tạp (N frame, d chiều, K cụm, T vòng lặp).", ["Phương pháp", "Thời gian", "Bộ nhớ", "Cần huấn luyện"], [
              ["TW-FINCH", "O(N²d)", "O(bN) theo khối", "không"],
              ["FINCH [@finch]", "O(N log N) ANN / O(N²d) exact", "O(N)", "không"],
              ["K-Means [@kmeans]", "O(NKdT)", "O(N + K)d", "không"],
              ["Phổ [@luxburg]", "O(N³) dày", "O(N²)", "không"],
              ["HAC liên kết", "O(N²) đến O(N² log N)", "O(N²)", "không"],
              ["CTE [@cte] / Mallow [@mallow]", "huấn luyện + Viterbi", "mô hình", "có"]], "complexity"),
          ("h2", "Kiểm thử và tính tất định"),
          ("p", "Bộ kiểm thử tự động có 212 ca tại thời điểm khoá mã và 271 ca ở trạng thái cuối (59 ca bổ sung sau khoá: 56 ca đối kháng so tinh chỉnh tăng dần với thuật toán trực tiếp và 3 ca cho nạp dữ liệu tự động; thuật toán không đổi). Các ca gồm: các tính chất của đồ thị 1-NN (giữ mọi hoà, bỏ tự thân, đối xứng hoá), tính bất biến của nhãn khi hoán vị tên cụm, tính giảm ít nhất một nửa số cụm theo từng mức, điều kiện dừng khi một mức chỉ còn một cụm, quy tắc chọn mức nhỏ nhất có số cụm không nhỏ hơn K, tính đơn điệu của Alg. 2, các trường hợp biên (N nhỏ, K lớn hơn số frame, mọi frame trùng nhau) và độ chính xác của các độ đo trên ví dụ tính tay. Mọi kết quả trong báo cáo được sinh lại từ mã đã khoá bằng một lệnh duy nhất, không dùng nguồn ngẫu nhiên ngoài K-Means (5 hạt giống) và bước loại 75% nền ở giao thức A (hạt giống cố định theo chỉ số video), nên hai lần chạy cho cùng số liệu."),
          ("p", "Cần lưu ý giới hạn của các kiểm thử này: chúng chứng minh mã khớp với đặc tả đã khoá (SPEC) và với tính chất toán học của thuật toán, nhưng không chứng minh đặc tả khớp với bài báo ở mọi chi tiết mà bài báo không nêu rõ, chẳng hạn cách xử lý hoà và cách chọn K trung bình. Vì vậy phần đối chiếu với mã tác giả (chạy như hộp đen sau khi khoá) là bằng chứng độc lập duy nhất về tính đúng đắn của phân hoạch: trùng 936/937 video Hollywood Extended và 149/149 video YouTube Instructions, nhưng chỉ 4/7 chuỗi Gesture."),
          ("p", "Về chính sách chọn K: K trung bình được làm tròn nửa lên từ số nhãn phân biệt trung bình mỗi hoạt động (có tính nền), nên phụ thuộc vào cách đếm nhãn nền; còn K = gt dùng số nhãn thật của từng video và do đó là một cận trên có sử dụng nhãn kiểm tra. Hai chính sách này được ghi riêng trong mọi bảng kết quả để người đọc không so sánh nhầm một phương pháp có thông tin nhãn với một phương pháp không có. Cùng lý do đó, giao thức A (loại 75% frame nền dựa trên nhãn) được gắn nhãn rõ là có hỗ trợ nhãn và được đối chiếu với giao thức B và C."),
          ("p", "**Khả năng tái lập số liệu.** Các tệp đặc trưng của tác giả có chiều dài lệch nhãn ở 849/937 video Hollywood Extended (từ −7 đến +11 frame); nhóm cắt cả hai về độ dài ngắn hơn và ghi lại quyết định này trong docs/DATA.md thay vì tự nội suy nhãn. Cột chỉ số frame đầu tiên của đặc trưng HE bị bỏ (65→64 chiều). YouTube Instructions thiếu video repot_0026 so với 150 video trong bài báo nên mọi số trên YTI tính trên 149 video. Những khác biệt dữ liệu nhỏ này có thể giải thích một phần chênh lệch tuyệt đối với bảng của bài báo, nhưng nhóm không thể tách riêng phần đóng góp của từng nguyên nhân, nên báo cáo chỉ nêu chúng như điều kiện đã biết chứ không dùng làm lời giải thích."),
          ("p", "**Chi phí tính toán thực tế.** Với N frame, bước đắt nhất là tích ma trận $N\\times N$ cho $G_f$ ở mức 0; nhờ xử lý theo khối nên bộ nhớ đỉnh là $O(1024\\cdot N)$ thay vì $O(N^2)$. Các mức sau chỉ tính trên số cụm, nhỏ hơn một nửa mức trước, nên tổng chi phí bị chi phối bởi mức đầu. Trên Hollywood Extended, thời gian trung bình đo được cho mỗi video chỉ cỡ 20 ms trên máy rảnh (bảng thời gian chạy ở Mục V). Do đó chi phí không phải là rào cản; độ chính xác của phân hoạch phụ thuộc nhiều hơn vào việc chọn α và K."),
          ("p", "**Phạm vi suy luận.** Mọi so sánh có ý nghĩa thống kê trong báo cáo đều dùng kiểm định Wilcoxon theo cặp trên từng video, vì các video của cùng một hoạt động không độc lập hoàn toàn nên p-value chỉ nên đọc như chỉ báo thô. Nhóm không hiệu chỉnh đa so sánh và không tinh chỉnh siêu tham số trên tập kiểm tra: α = 1, K trung bình và giao thức dữ liệu đều được khoá trong SPEC trước khi đo."),
          ("h2", "Chi tiết cài đặt"),
          ("p", "Ma trận W được tính theo khối 1024 hàng: $G_f$ là tích ma trận giữa khối đặc trưng đã chuẩn hoá và toàn bộ đặc trưng (BLAS), nhân với $|\\Delta t|^{\\alpha}/N^{\\alpha}$, rồi đường chéo bị che bằng ∞, lấy giá trị nhỏ nhất mỗi hàng và mọi vị trí bằng giá trị đó theo so sánh `==` trên float64. Chỉ các cạnh 1-NN (O(N) cạnh) được giữ, và thành phần liên thông được lấy bằng SciPy. Nhãn cụm được đánh số theo frame nhỏ nhất của mỗi cụm nên toàn bộ thuật toán tất định, không dùng số ngẫu nhiên. Sai số làm tròn âm rất nhỏ của $G_f$ được kẹp về 0, nên hai frame gần như trùng appearance có thể hoà ở W = 0 và cùng được nối."),
          ("p", "Hệ quả của việc định nghĩa hoà bằng đẳng thức float64 là kết quả phụ thuộc vào thứ tự phép cộng trong tích ma trận và độ chính xác số khi hai giá trị W rất gần nhau. Nhóm nghi ngờ đây là một nguyên nhân khả dĩ khiến cài đặt của mình không trùng mã tác giả ở một số chuỗi Gesture, nhưng chưa chứng minh được điều đó (Mục V-F). Sau khi khoá mã, bước tinh chỉnh Alg. 2 được viết lại theo dạng tăng dần: ma trận W giữa các cụm được giữ lại và mỗi lần gộp chỉ tính lại hàng và cột của cụm mới (trung bình vẫn tính lại từ frame gốc). Dạng này cho cùng kết quả với vòng lặp đã khoá, đã được kiểm tra trên 100 cấu hình ngẫu nhiên và 471 video thật, và cần thiết để chạy các trường hợp suy biến khi α = 0 (chi phí từ $O(N^3 d)$ xuống $O(N^2 d)$ cho mỗi video)."),
          ("p", "**Truy vết thực nghiệm.** Mỗi cấu hình (tập × phương pháp × K × seed × α) được ghi thành một run W&B ở chế độ offline rồi đồng bộ, với tên ổn định, cấu hình (bảng K, giao thức, phiên bản thư viện, SHA-256 của mã đã khoá), metric theo từng video và tệp CSV theo video. Thu thập thông tin máy, mã nguồn và console bị tắt, và nhóm quét các tệp run để tìm tên máy, đường dẫn tuyệt đối, email và token trước khi cho phép tải lên (docs/WANDB_PRIVACY.md). Sau khi quét không còn phát hiện đáng ngại, 74 run cuối (mỗi thí nghiệm cuối đúng một run) đã được đồng bộ lên dự án W&B công khai tw-finch-group22 và được đối chiếu với kết quả cục bộ; các run pilot và trùng bị loại khỏi danh sách đồng bộ."),
]

    # ---------------- IV
    B += [("h1", "Phân tích phản biện"),
          ("h2", "Điểm mạnh (có bằng chứng)"),
          ("ul", [f"*Không cần huấn luyện, nhanh và tất định:* không có seed và không có tham số học. Đo trên máy rảnh (CPU cá nhân, NumPy, một tiến trình), một video HE (≈760 frame) mất trung bình {he_tw_ms:.1f} ms với K chuẩn (Bảng @tab:runtime). Con số này không so trực tiếp được với 0.16 s/video của bài báo vì khác phần cứng và độ dài video.",
                  f"*Trọng số thời gian thực sự có tác dụng khi video có nhiều hành động:* trên YTI-A, bỏ hệ số thời gian (α = 0) làm MoF giảm từ {f(AB('YTI-A',1,'mof'))} xuống {f(AB('YTI-A',0,'mof'))}, và phân mảnh trung vị tăng từ {f(AB('YTI-A',1,'fragmentation_median'),2)} lên {f(AB('YTI-A',0,'fragmentation_median'),2)} (Bảng @tab:ablation).",
                  f"*Dễ tái lập:* thuật toán đủ đơn giản để một bản cài đặt độc lập trùng phân hoạch với mã tác giả trên {agree_he['identical_partitions_avgK']}/{agree_he['videos']} video HE.",
                  "*Phân cấp có thể diễn giải:* mỗi mức là một phân đoạn thô dần. Người dùng có thể chọn mức theo nhu cầu mà không chạy lại thuật toán."]),
          ("h2", "Hạn chế"),
          ("ul", ["*Cần biết K:* để báo cáo kết quả, bài báo dùng K bằng số hành động trung bình của *activity*, mà activity là nhãn ở mức video. K = gt/video thì dùng hẳn nhãn của từng video. Phần \"không giám sát\" vì thế chỉ đúng với phân cấp, không đúng với kết quả cuối.",
                  f"*Giả định một hành động là một khối thời gian:* trung bình thời gian $\\bar t_c$ chỉ có nghĩa khi cụm gọn theo thời gian. Với các pha lặp lại (tập Gesture), TW-FINCH thua K-Means ({f(float(g.loc['T09-GES-twfinch-avg','mof']))} so với {f(km_g[0])}). Đây cũng là hạn chế thứ hai mà bài báo tự nêu ở trang 8.",
                  "*O(N²) theo số frame:* với video dài (50Salads trung bình 11 788 frame), ma trận W có khoảng 1.4·10⁸ phần tử. Tính theo khối thì vẫn chạy được, nhưng không có lối tắt ANN như FINCH.",
                  f"*Có thể nhạy với sai số số học khi W rất nhỏ:* trên toạ độ Kinect thô, W gần nhất cỡ 1e-8 (đo được). Mã tác giả không trùng với bản của nhóm trên {same_g[0]}/{same_g[1]} chuỗi Gesture. Nhóm nghi ngờ độ chính xác số nhưng chưa chứng minh được, nên đây chỉ là một giả thuyết."]),
          ("h2", "Giả định ngầm"),
          ("ul", ["Đặc trưng frame có ý nghĩa với cosine (IDT, VGG). Toạ độ tuyệt đối chưa chuẩn hoá theo vị trí người thì không thoả.",
                  "Background được xử lý như một \"hành động\" và được tính trong K (HE) hoặc bị loại bớt nhờ nhãn (YTI). Bài báo không nêu rõ điều này, nhưng nó ảnh hưởng mạnh đến kết quả (Mục V-C).",
                  "Thời gian đều: t = 1..N giả định tốc độ frame cố định và không có frame bị rơi."]),
          ("h2", "Phản biện thiết kế thực nghiệm của bài báo"),
          ("ul", ["*Metric không được định nghĩa:* bài báo không cho công thức F1 và IoU. Driver của tác giả tính IoU = tổng Jaccard chia cho K (phạt khi số cụm khác số lớp), F1 là macro của sklearn trên mọi nhãn kể cả background, và MoF là trung bình theo video. Đây không phải MoF theo frame trên cả tập như tên \"mean over frames\" gợi ý.",
                  "*Lọc background bằng nhãn trên YTI:* việc loại 75% background (\"follow previous works\") dùng nhãn GT. Kết quả Table 4 do đó không còn hoàn toàn không giám sát. Bài báo cũng không nói lọc ở bước nào.",
                  "*So sánh với Mallow/CTE không cùng giao thức:* Hungarian theo từng video (TW-FINCH) dễ hơn Hungarian trên toàn activity (Mallow, CTE). Bài báo có đánh dấu \"*\" nhưng vẫn so sánh trực tiếp.",
                  "*\"Trường hợp đặc biệt của FINCH\":* bài báo (tr. 4–5) gọi TW-FINCH là trường hợp đặc biệt của FINCH. Kết quả của nhóm cho thấy quan hệ ngược lại: khi bỏ hệ số thời gian (α = 0) và không có hoà, TW-FINCH cho đúng phân hoạch của FINCH-cosine (Mệnh đề 2), nên FINCH là trường hợp α = 0 của TW-FINCH. Điểm này quan trọng vì nó cho phép tách đóng góp của thời gian khỏi phần thừa kế từ FINCH.",
                  "*Kết luận \"vượt baseline trên cả 5 tập\":* chính Table 7 cho thấy TW-FINCH thấp hơn FINCH và K-Means trên HE. Bài báo có thừa nhận điều này ở trang 8, nhưng mục 4.1 vẫn viết \"consistently outperforms all baselines\"."]),
          ("h2", "Hướng mở rộng"),
          ("ul", ["*Trọng số thời gian thích nghi:* chọn α hoặc thang thời gian theo từng video, ví dụ từ tự tương quan của đặc trưng, thay cho G_t tuyến tính cố định. Ablation cho thấy α tối ưu khác nhau giữa các tập.",
                  "*Ước lượng K không dùng nhãn:* chọn mức trong phân cấp bằng chỉ số nội tại (silhouette, độ ổn định) để bỏ phụ thuộc vào K của activity.",
                  "*Cụm theo đoạn thay vì theo khối:* với dữ liệu có hành động lặp lại (Gesture), có thể dùng TW-FINCH để tạo *đoạn* rồi phân cụm các đoạn bằng appearance thuần, tách bài toán \"tìm ranh giới\" khỏi bài toán \"gán nhãn\".",
                  "*Xấp xỉ cho video dài:* chỉ tính W trong một cửa sổ thời gian (vì G_t lớn thì W lớn), giảm chi phí từ O(N²) xuống O(Nw)."])]

    # ---------------- V Experiments
    def recon_rows(df, metric_list, ds_label):
        rows = []
        for _, r in df.iterrows():
            if r.metric not in metric_list:
                continue
            rows.append([ds_label, f"{r.method}/{r.k_mode}" + (f"/{r.protocol}" if "protocol" in r and isinstance(r.protocol, str) else ""),
                         r.metric.upper(), f(r.ours, 2) + (f" ± {f(r.ours_sd,2)}" if r.n_runs > 1 else ""),
                         f(r.paper) if not pd.isna(r.paper) else "N/A", f(r.abs_gap, 2) if not pd.isna(r.abs_gap) else "N/A",
                         f(r.rel_gap_pct, 1) if not pd.isna(r.rel_gap_pct) else "N/A"])
        return rows

    he_rows = [[n, f(H(r, "mof")), f(H(r, "mof_macro")), f(H(r, "iou")), f(H(r, "nmi")), f(H(r, "ari")), p] for n, r, p in [
        ("Equal Split", "T06-HE-equal_split-avg", "24.6 / 39.6"),
        ("FINCH", "T06-HE-finch-avg", "37.1 / 56.8"),
        ("TW-FINCH (ours)", "T06-HE-twfinch-avg", "35.0 / 55.0"),
        ("TW-FINCH tác giả", "T06-HE-twfinch-author-avg", "—"),
        ("TW-FINCH K=gt (ours)", "T06-HE-twfinch-gt", "38.5 / 57.8"),
        ("TW-FINCH K=gt tác giả", "T06-HE-twfinch-author-gt", "—"),
        ("FINCH tác giả", "T06-HE-finch-author-avg", "—")]]
    he_rows.insert(1, ["K-Means (5 seed)", f"{f(km_he[0])}±{f(km_he[1],2)}", f(KM(he, 'T06-HE-kmeans', 'mof_macro')[0]),
                       f(KM(he, 'T06-HE-kmeans', 'iou')[0]), f(KM(he, 'T06-HE-kmeans', 'nmi')[0]), f(KM(he, 'T06-HE-kmeans', 'ari')[0]), "33.2 / 55.3"])

    def Y(df, r, c="mof"):
        return float(df.loc[r, c])

    y_rows = [[n, f(Y(ya, r)), f(Y(ya, r, "mof_macro")), f(Y(ya, r, "f1")), f(Y(ya, r, "iou")), f(Y(ya, r, "nmi")), p] for n, r, p in [
        ("Equal Split", "T07-YTI-A-equal_split-avg", "27.8 / 30.2"),
        ("FINCH", "T07-YTI-A-finch-avg", "35.4 / 44.8"),
        ("TW-FINCH (ours)", "T07-YTI-A-twfinch-avg", "48.2 / 56.7"),
        ("TW-FINCH tác giả", "T07-YTI-A-twfinch-author-avg", "—"),
        ("TW-FINCH K=gt (ours)", "T07-YTI-A-twfinch-gt", "51.9 / 58.6"),
        ("TW-FINCH K=gt tác giả", "T07-YTI-A-twfinch-author-gt", "—")]]
    y_rows.insert(1, ["K-Means (5 seed)", f"{f(km_ya[0])}±{f(km_ya[1],2)}", f(KM(ya, 'T07-YTI-A-kmeans', 'mof_macro')[0]),
                      f(KM(ya, 'T07-YTI-A-kmeans', 'f1')[0]), f(KM(ya, 'T07-YTI-A-kmeans', 'iou')[0]), f(KM(ya, 'T07-YTI-A-kmeans', 'nmi')[0]), "29.4 / 38.5"])
    yb_rows = [[n, f(Y(yb, r)), f(Y(yb, r, "mof_macro")), f(Y(yb, r, "f1")), f(Y(yb, r, "iou"))] for n, r in [
        ("Equal Split", "T07-YTI-B-equal_split-avg"), ("K-Means s42", "T07-YTI-B-kmeans-avg-s42"),
        ("FINCH", "T07-YTI-B-finch-avg"), ("TW-FINCH", "T07-YTI-B-twfinch-avg"), ("TW-FINCH K=gt", "T07-YTI-B-twfinch-gt")]]
    yb_rows.append(["TW-FINCH, giao thức C", f(yc["protocol_C_twfinch_avg"]["mof"]), f(yc["protocol_C_twfinch_avg"]["mof_macro"]),
                    f(yc["protocol_C_twfinch_avg"]["f1"]), f(yc["protocol_C_twfinch_avg"]["iou"])])

    abl_rows = [[r.dataset, f"{r.alpha:g}", f(r.mof), f(r.mean_d_mof_vs_a1, 2), f"{r.wins}/{r.losses}/{r.ties}",
                 f"{r.wilcoxon_p:.2g}" if not np.isnan(r.wilcoxon_p) else "—", f(r.fragmentation_median, 2), f(r.seg_len_mean, 0)]
                for r in abp.itertuples()]

    g_rows = [[n, f(float(g.loc[r, "mof"])), f(float(g.loc[r, "iou"])), f(float(g.loc[r, "f1"])), f(float(g.loc[r, "nmi"])), f(float(g.loc[r, "ari"]))]
              for n, r in [("Equal Split", "T09-GES-equal_split-avg"), ("FINCH", "T09-GES-finch-avg"), ("TW-FINCH α=1", "T09-GES-twfinch-avg"),
                           ("TW-FINCH α=0", "T09-GES-twfinch-avg-a0"), ("TW-FINCH α=2", "T09-GES-twfinch-avg-a2"), ("TW-FINCH tác giả", "T09-GES-twfinch-author-avg")]]
    g_rows.insert(1, ["K-Means (5 seed)", f"{f(km_g[0])}±{f(km_g[1],2)}", f(KM(g, 'T09-GES-kmeans', 'iou')[0]), f(KM(g, 'T09-GES-kmeans', 'f1')[0]),
                      f(KM(g, 'T09-GES-kmeans', 'nmi')[0]), f(KM(g, 'T09-GES-kmeans', 'ari')[0])])

    B += [("h1", "Tái lập thực nghiệm"),
          ("h2", "Các điểm bài báo chưa nêu và quyết định của nhóm"),
          ("p", "Bài báo không đủ chi tiết để tái lập mà không đưa ra quyết định. Bảng @tab:decisions liệt kê từng điểm, quyết định của nhóm (khoá trước khi đo, docs/SPEC.md) và cơ sở. Không quyết định nào được chọn theo mức khớp với số liệu đã công bố."),
          ("table", "Điểm chưa rõ trong bài báo và quyết định của nhóm.", ["Điểm", "Quyết định", "Cơ sở"], [
              ["Làm tròn K theo activity", "round half-up của số nhãn trung bình, tính cả background", "bài báo chỉ nói \"average number of actions\" (tr. 6)"],
              ["Hoà chính xác trong 1-NN", "nối mọi giá trị min", "nghĩa đen của Eq. 4 (W ≤ min)"],
              ["Đường chéo", "loại tường minh (W = ∞)", "G_f có thể > 1 với đặc trưng có dấu"],
              ["Vector 0", "giữ nguyên 0, G_f = 1", "chuẩn hoá L2 không xác định"],
              ["N ở các mức trên", "số frame gốc", "chia hằng số không đổi argmin"],
              ["Không có mức nào ≥ K", "bắt đầu từ N cụm đơn (mức 0)", "Alg. 2 không nói rõ"],
              ["Cặp gộp (Alg. 2, dòng 7)", "cặp 1-NN có W nhỏ nhất, hoà → chỉ số nhỏ nhất", "\"one merge at a time\""],
              ["Background HE", "là một lớp bình thường", "\"3 (including background)\" (tr. 7)"],
              ["Lọc 75% background YTI", "ngẫu nhiên, trước khi phân cụm, seed 42 (giao thức A)", "bài báo chỉ nói \"remove a ratio τ = 75%\""],
              ["Định nghĩa F1, IoU", "định nghĩa riêng (Mục V-A), báo thêm định nghĩa của driver tác giả", "bài báo không định nghĩa"],
              ["Tổng hợp MoF", "theo frame (chính) và macro theo video", "bài báo không nói rõ"],
              ["Lệch độ dài đặc trưng/nhãn (HE)", "cắt về độ dài ngắn hơn", "không có thông tin căn chỉnh"],
              ["Equal Split", "nhãn = ⌊iK/N⌋", "bài báo: \"chia K phần bằng nhau\""]], "decisions"),
          ("h2", "Kiểm thử cài đặt"),
          ("p", f"Bộ kiểm thử gồm {sum(_cnt.values())} test (Bảng @tab:tests), đều đạt (112 test đầu tiên đạt trước khi khoá mã). Điểm quan trọng nhất là so với cài đặt **brute-force** viết tách biệt cho phân cấp và tinh chỉnh, với α ∈ {{0, 0.5, 1, 2}}, đặc trưng có dấu và nhiều kích thước khối. Sau khi khoá, nhóm đổi bước tinh chỉnh sang dạng tăng dần để chạy được trường hợp suy biến ở α = 0 (docs/FREEZE.md). Test tương đương so sánh dạng mới với dạng đã khoá trên 100 cấu hình ngẫu nhiên và trên 471 video thật, không có sai khác."),
          ("table", "Các nhóm test.", ["Tệp", "Nội dung chính", "#test"], [
              ["test_model.py", "ví dụ tay Eq. 1–4; brute-force (4 giá trị α × 8 seed, mọi K); dense = blocked; singleton, 2 frame; K và đầu vào không hợp lệ; vector 0/hằng; trùng lặp; thành phần rời; thời gian bằng nhau; lồng nhau và dừng; bất biến hoán vị chiều và thang đo", str(_cnt.get("test_model.py", 0))],
              ["test_refine_equivalence.py", "tinh chỉnh tăng dần = vòng lặp đã khoá (α × seed × K)", str(_cnt.get("test_refine_equivalence.py", 0))],
              ["test_metrics.py", "Hungarian chữ nhật so với brute-force; hoán vị nhãn; IoU/F1 tính tay; mặt nạ background; MoF theo frame và macro", str(_cnt.get("test_metrics.py", 0))],
              ["test_finch_baseline.py", "kiểm tra lại FINCH tiền nhiệm (ví dụ hình 1 của FINCH, lồng nhau, tinh chỉnh)", str(_cnt.get("test_finch_baseline.py", 0))],
              ["test_utils.py", "Equal Split, làm tròn, độ lệch tương đối, baseline", str(_cnt.get("test_utils.py", 0))]], "tests"),
          ("h2", "Dữ liệu, giao thức và kiểm chứng cài đặt"),
          ("p", "Dữ liệu đặc trưng do tác giả công bố (tar 4.05 GB, SHA-256 83e52d4b…f10f1), gồm Hollywood Extended [@bojanowski] và Inria Instructional Videos [@alayrac]. Bảng @tab:data so sánh thống kê với Table 2 của bài báo. Đặc trưng HE có 65 cột, trong đó cột 0 là chỉ số frame (0..N−1, kiểm tra trên cả 937 tệp) và bị loại. 849/937 video HE có số dòng đặc trưng khác số nhãn (lệch −7 đến +11 frame). Nhóm cắt cả hai về độ dài ngắn hơn. YTI chỉ có 149 video (thiếu repot_0026)."),
          ("table", "Dữ liệu dùng trong tái lập so với Table 2 của [@twfinch].", ["Tập", "#video", "frame/video", "chiều", "background", "K chuẩn"], [
              ["HE (ours)", "937", "833.7", "64", "60.5%", "3"], ["HE (bài báo)", "937", "835", "64", "61%", "—"],
              ["YTI (ours)", "149", "516.6", "3000", "63.4%", "6–10"], ["YTI (bài báo)", "150", "520", "3000", "63.5%", "—"],
              ["Gesture (mới)", "7 chuỗi", "1414.4", "18", "—", "5"]], "data"),
          ("p", "Giao thức được khoá trước khi đo (docs/SPEC.md). Hungarian một-một trên từng video. **MoF theo frame** (chính) = tổng frame đúng / tổng frame của cả tập. *MoF macro* là trung bình theo video. IoU là trung bình theo lớp GT trong video, rồi trung bình theo video. F1 là F1 mức frame trên các lớp không phải background. NMI dùng chuẩn hoá trung bình cộng [@vinh], ARI theo [@hubert], cả hai trung bình theo video, cài đặt bằng scikit-learn [@sklearn]. K chuẩn = làm tròn lên từ .5 của số nhãn khác nhau trung bình trong activity (tính cả background). Các K này trùng hoàn toàn với bảng K cài cứng trong mã tác giả. K-Means chạy 5 seed (42–46), các phương pháp còn lại tất định."),
          ("p", f"**Kiểm chứng.** 112 test (brute-force với α ∈ {{0, 0.5, 1, 2}}, dense = blocked, hoà, frame trùng, đặc trưng hằng/0, K không hợp lệ, Hungarian chữ nhật) đều đạt trước khi freeze. Mã tác giả ở HEAD (aed08bc) báo `NameError` trong nhánh `req_clust`, nên nhóm ghim commit c6cf7b6 (2022-09-07) và chạy không sửa đổi trong venv riêng với *cùng mảng đầu vào*. Phân hoạch trùng tuyệt đối trên {agree_he['identical_partitions_avgK']}/{agree_he['videos']} video HE, {same_he_gt[0]}/{same_he_gt[1]} (K = gt), và {same_y_avg[0]}/{same_y_avg[1]}, {same_y_gt[0]}/{same_y_gt[1]} trên YTI."),
          ("h2", "Hollywood Extended (Table 7)"),
          ("table", "HE, 937 video, giữ background như một lớp. Cột cuối: IoU / MoF của Table 7. Giá trị K-Means là trung bình ± độ lệch chuẩn qua 5 seed.", ["Phương pháp", "MoF", "MoF macro", "IoU", "NMI", "ARI", "Bài báo"], he_rows, "he"),
          ("p", f"Bảng @tab:he cho thấy TW-FINCH (K chuẩn) đạt MoF {f(H('T06-HE-twfinch-avg'))} và IoU {f(H('T06-HE-twfinch-avg','iou'))}, gần với 55.0/35.0 của bài báo. Với K = gt/video, IoU {f(H('T06-HE-twfinch-gt','iou'))} khớp sát 38.5. FINCH của chúng tôi ({f(H('T06-HE-finch-avg'))}) thấp hơn con số 56.8 của bài báo, nhưng trùng với FINCH của tác giả chạy trên cùng đầu vào ({f(H('T06-HE-finch-author-avg'))}). Equal Split cao hơn bài báo rất nhiều ({f(H('T06-HE-equal_split-avg'))} so với 39.6). Bài báo không mô tả Equal Split chi tiết hơn \"chia K phần bằng nhau\". **So sánh âm của bài báo:** Table 7 cho FINCH (56.8) cao hơn TW-FINCH (55.0). Trên cùng đầu vào, nhóm đo được TW-FINCH thắng/thua/hoà FINCH ở {pair_he['wins']}/{pair_he['losses']}/{pair_he['ties']} video, ΔMoF trung bình {f(pair_he['mean_d_mof'],2)} điểm (Wilcoxon p = {pair_he['wilcoxon_p']:.2g}). " + ("Dấu âm được tái lập" if pair_he['mean_d_mof'] < 0 else "Như vậy dấu âm **không** được tái lập") + (", và khác biệt có ý nghĩa thống kê." if pair_he['wilcoxon_p'] < 0.05 else ", nhưng khác biệt không có ý nghĩa thống kê: hai phương pháp tương đương trên HE.") + f" Tách theo số nhãn GT: TW-FINCH kém hơn ở {pair_by[0]['d_mof_count']} video chỉ có 2 nhãn (ΔMoF {f(pair_by[0]['d_mof_mean'],2)}) và tốt hơn ở {pair_by[1]['d_mof_count']} video có 3 nhãn (ΔMoF {f(pair_by[1]['d_mof_mean'],2)}). Kết quả này nhất quán với giải thích ở trang 8 của bài báo: với rất ít cụm, việc sắp thứ tự theo thời gian không giúp ích. Hình @fig:he_tl minh hoạ video mà TW-FINCH thua nhiều nhất."),
          ("fig", str(FIG / "he_timeline_lose.png"), f"HE video {he_lose} (TW-FINCH thua FINCH nhiều nhất về MoF): GT và dự đoán (đã ánh xạ Hungarian) của Equal Split, K-Means, FINCH, TW-FINCH. Xám nhạt = background.", "he_tl", "wide"),
          ("fig", str(FIG / "he_timeline_win.png"), f"HE video {he_win} (TW-FINCH thắng FINCH nhiều nhất về MoF), cùng cách trình bày.", "he_tl2", "wide"),
          ("table", "HE: chênh lệch ghép cặp TW-FINCH − FINCH (K chuẩn = 3) theo số nhãn GT của video. Giá trị là trung bình theo video, đơn vị điểm %.", ["#nhãn GT", "#video", "ΔMoF", "ΔIoU"],
           [[str(r["n_gt"]), str(r["d_mof_count"]), f(r["d_mof_mean"], 2), f(r["d_iou_mean"], 2)] for r in pair_by], "hebyn"),
          ("p", "Bảng @tab:hebyn cho thấy dấu của chênh lệch đổi theo số nhãn: với video chỉ có 2 nhãn (background và một hành động), K = 3 là K *thừa* và TW-FINCH, vốn ưu tiên các đoạn liền mạch, chia nhỏ thêm một cụm theo thời gian. Với video có từ 3 nhãn, trọng số thời gian giúp ích. Vì K chuẩn của HE là một giá trị chung (3) cho cả tập, phần lớn khác biệt giữa hai phương pháp phụ thuộc vào mức độ khớp giữa K và số nhãn thật của từng video. Đây là diễn giải của nhóm dựa trên số liệu theo từng nhóm video, chưa được kiểm tra bằng một thực nghiệm riêng."),
          ("h2", "YTI (Table 4) và ảnh hưởng của background"),
          ("table", "YTI giao thức A (loại 75% background trước khi phân cụm, seed 42; *dùng nhãn*). Cột cuối: F1 / MoF của Table 4. F1 của nhóm có định nghĩa khác, không so sánh trực tiếp được.", ["Phương pháp", "MoF", "MoF macro", "F1*", "IoU", "NMI", "Bài báo"], y_rows, "yti"),
          ("p", f"Theo giao thức A, TW-FINCH đạt MoF {f(Y(ya,'T07-YTI-A-twfinch-avg'))} so với 56.7 của bài báo, và cao hơn FINCH ({f(Y(ya,'T07-YTI-A-finch-avg'))}), K-Means ({f(km_ya[0])}) và Equal Split ({f(Y(ya,'T07-YTI-A-equal_split-avg'))}). **Thứ hạng TW-FINCH > FINCH/K-Means được giữ, nhưng biên độ nhỏ hơn nhiều so với bài báo** (chênh lệch với FINCH chỉ {f(Y(ya,'T07-YTI-A-twfinch-avg')-Y(ya,'T07-YTI-A-finch-avg'))} điểm so với 11.9 điểm ở Table 4). Các baseline của nhóm mạnh hơn hẳn: Equal Split {f(Y(ya,'T07-YTI-A-equal_split-avg'))} so với 30.2, K-Means {f(km_ya[0])} so với 38.5, FINCH {f(Y(ya,'T07-YTI-A-finch-avg'))} so với 44.8. Vì Equal Split chỉ phụ thuộc K và N, chênh lệch lớn này nghĩa là cách tính hoặc tập frame của bài báo khác với nhóm, và nhóm không thể xác minh khác ở đâu. Một quan sát (không phải giải thích đã kiểm chứng): các baseline của nhóm trên giao thức B (K-Means {f(Y(yb,'T07-YTI-B-kmeans-avg-s42'))}, FINCH {f(Y(yb,'T07-YTI-B-finch-avg'))}) gần với 38.5 và 44.8 của bài báo hơn nhiều so với giao thức A, trong khi Equal Split B ({f(Y(yb,'T07-YTI-B-equal_split-avg'))}) vẫn cao hơn 30.2; một khả năng là bài báo chạy baseline không loại background nhưng nhóm không có bằng chứng, và không chỉnh giao thức để khớp số. Trên giao thức B (Bảng @tab:ytib), FINCH ({f(Y(yb,'T07-YTI-B-finch-avg'))}) thậm chí nhỉnh hơn TW-FINCH ({f(Y(yb,'T07-YTI-B-twfinch-avg'))}) về MoF, trong khi TW-FINCH cao hơn về F1 của nhóm ({f(Y(yb,'T07-YTI-B-twfinch-avg','f1'))} so với {f(Y(yb,'T07-YTI-B-finch-avg','f1'))}). Seed lọc background chỉ làm MoF dao động trong khoảng {f(min(s['mof'] for s in yc['filter_seed_sensitivity']),2)}–{f(max(s['mof'] for s in yc['filter_seed_sensitivity']),2)} (độ lệch chuẩn {f(yc['filter_seed_mof_sd'],2)}). Bảng @tab:ytib cho thấy ảnh hưởng của background: giữ toàn bộ (B) cho MoF {f(Y(yb,'T07-YTI-B-twfinch-avg'))} (bài báo 43.4). Nếu phân cụm trên toàn bộ frame rồi chỉ loại background khi đánh giá (giao thức C), MoF là {f(yc['protocol_C_twfinch_avg']['mof'])}. Giao thức C ({f(yc['protocol_C_twfinch_avg']['mof'])}) gần như trùng giao thức A ({f(Y(ya,'T07-YTI-A-twfinch-avg'))}): trên dữ liệu này, loại background *trước* hay *sau* khi phân cụm ít làm đổi MoF. Chênh lệch lớn nằm giữa A và B ({f(Y(yb,'T07-YTI-B-twfinch-avg'))}), tức là việc có chấm điểm các frame background hay không. Đây chính là hiệu ứng mà bài báo mô tả (56.7 → 43.4)."),
          ("table", "YTI: giao thức B (giữ toàn bộ background, 149 video) và C (phân cụm trên toàn bộ frame, đánh giá trên các frame giao thức A giữ lại).", ["Phương pháp", "MoF", "MoF macro", "F1*", "IoU"], yb_rows, "ytib"),
          ("table", "YTI giao thức A: MoF theo frame theo từng activity (K chuẩn của activity là 6–10).", ["Activity", "#video", "Equal Split", "K-Means (s42)", "FINCH", "TW-FINCH"], act_rows, "yact"),
          ("fig", str(FIG / "yti_timeline.png"), "YTI changing_tire_0023 (cũng là video ở Fig. 3b của bài báo), giao thức A: dự đoán của các phương pháp (đã ánh xạ Hungarian). Đây là một video minh hoạ, không phải bằng chứng thống kê.", "yti_tl", "wide"),
          ("h2", "Mẫu số: 149 hay 150 video YTI"),
          ("p", f"Bảng 2 của bài báo ghi 150 video YTI. Archive của tác giả chứa {den['features']} tệp đặc trưng, {den['gt_main']} tệp nhãn và {den['gt_idt']} tệp nhãn `_idt` (nhịp frame IDT, độ dài khác nên không dùng), tức {den['valid_pairs']} cặp hợp lệ. Với 5 activity × 30 video đánh số liên tục, **chỉ repot_0026 vắng ở cả đặc trưng lẫn nhãn** (repot có {den['per_activity_features']['repot']} video, bốn activity còn lại 30). Không có tệp thừa hay cặp bị loại do lỗi mã: mọi giao thức A/B/C và mọi phép so với mã tác giả đều dùng đủ {den['author_matched_ids_A']}/{den['valid_pairs']} video (Bảng @tab:den). Giao thức A giữ {den['bg_removal']['frames_after']} trong {den['bg_removal']['frames_before']} frame (loại 75% frame background, `default_rng(42 + chỉ số video)`, dùng nhãn), còn B giữ toàn bộ. Nhóm không biết video thứ 150 là gì và không thay thế nó; mọi số YTI của nhóm vì thế tính trên 149 video, và so sánh tuyệt đối với bài báo chỉ mang tính định hướng. MoF của báo cáo là MoF theo frame trên toàn tập (tổng frame đúng / tổng frame); MoF trung bình theo video (macro) được báo cáo riêng. Phần số liệu phụ trợ NMI/ARI dùng `sklearn` (NMI trung bình số học). Phân hoạch của nhóm trùng mã tác giả ở 149/149 video với giao thức A, nhưng ở giao thức B chênh {int(PE('YTI-B','TW-FINCH ours','TW-FINCH author code').wins + PE('YTI-B','TW-FINCH ours','TW-FINCH author code').losses)} video (MoF {f(den['protocol_denominators']['B/twfinch-avg']['mof_frame_weighted'], 2)} so với {f(den['protocol_denominators']['B/twfinch-author-avg']['mof_frame_weighted'], 2)}); nhóm chưa phân tích video đó."),
          ("table", "Mẫu số thực tế của từng cấu hình YTI (K chuẩn, trừ khi ghi gt). Mọi cấu hình đánh giá cùng 149 video.", ["Cấu hình", "#video", "#frame", "MoF frame (%)", "MoF macro (%)"], den_rows, "den"),
          ("h2", "Đối chiếu số liệu và phân tích sai lệch"),
          ("p", f"Bảng @tab:recon liệt kê độ lệch tuyệt đối và tương đối 100·|ours − paper|/|paper|. Các phép so sánh F1 được đánh dấu là *không tương thích định nghĩa*. Vì phân hoạch đã trùng với mã tác giả, nhóm tìm nguyên nhân sai lệch ở giao thức. (i) **Cách tổng hợp metric:** áp dụng định nghĩa của driver tác giả (MoF trung bình theo video, IoU = ΣJaccard/K, F1 macro sklearn kể cả background) lên chính dự đoán của nhóm cho HE MoF/IoU = {f(agree_he['author_style_metrics_ours_avgK']['mof_a'])}/{f(agree_he['author_style_metrics_ours_avgK']['iou_a'])}, gần như trùng 55.0/35.0. Trên YTI-A, cách tính này cho MoF/F1/IoU = {f(yas['mof_a'])}/{f(yas['f1_a'])}/{f(yas['iou_a'])}. (ii) **Lọc background:** bài báo không công bố tập frame bị loại. Nhóm đo được MoF dao động nhỏ theo seed lọc, và giai đoạn lọc (A so với C) ít ảnh hưởng, nên yếu tố này khó giải thích sai lệch ở các baseline YTI. Nguyên nhân sai lệch ở baseline (đặc biệt Equal Split) vẫn chưa được xác định. (iii) **Đầu vào:** driver Python của tác giả đọc cả cột chỉ số frame (65 chiều) và không chạy được trên các video HE lệch độ dài. Như vậy số trong bài báo nhiều khả năng đến từ bản Matlab hoặc một pipeline khác mà nhóm không có. Nhóm không chỉnh bất kỳ thiết lập nào để khớp số liệu."),
          ("table", "Đối chiếu với bài báo (đơn vị %). Rel. = 100·|ours − paper|/|paper|. Dòng F1: định nghĩa không được xác minh nên chỉ mang tính tham khảo.", ["Tập", "Cấu hình", "Metric", "Ours", "Bài báo", "|Δ|", "Rel.%"],
           recon_rows(rhe[~rhe.method.str.contains("author")], ("iou", "mof"), "HE") + recon_rows(ry[~ry.method.str.contains("author")], ("f1", "mof"), "YTI"), "recon"),
          ("h2", "Ablation: số mũ thời gian α"),
          ("p", f"Mọi thiết lập được giữ nguyên, chỉ thay α ở cả Alg. 1 và Alg. 2 (Bảng @tab:ablation, Hình @fig:ablation). Trên YTI-A, thêm hệ số thời gian nâng MoF từ {f(AB('YTI-A',0,'mof'))} (α = 0) lên {f(AB('YTI-A',0.5,'mof'))} (α = 0.5) và {f(AB('YTI-A',1,'mof'))} (α = 1, bài báo), với Wilcoxon p = {AB('YTI-A',0,'wilcoxon_p'):.2g} khi so α = 0 với α = 1. Giá trị α của bài báo không phải là tối ưu trên tập này. Nhóm chỉ báo cáo điều đó, không chọn lại α theo kết quả. Đồng thời độ dài đoạn dự đoán tăng từ {f(AB('YTI-A',0,'seg_len_mean'),0)} lên {f(AB('YTI-A',1,'seg_len_mean'),0)} frame (GT: {f(AB('YTI-A',1,'gt_seg_len_mean'),0)}). Đây đúng là cơ chế bài báo tuyên bố: hệ số thời gian làm giảm phân mảnh. α = 2 cho {f(AB('YTI-A',2,'mof'))}. Trên HE, α = 0 cho {f(AB('HE',0,'mof'))} so với {f(AB('HE',1,'mof'))} của α = 1. Chênh lệch nhỏ hơn nhiều so với YTI-A, và (xem dưới) một phần đến từ frame đặc trưng toàn 0 chứ không chỉ từ hệ số thời gian. Kiểm chứng Mệnh đề 2 (khi không có hoà): TW-FINCH α = 0 và FINCH cho MoF trùng tuyệt đối trên {ab['alpha0_vs_finch']['HE']['identical_mof_videos']}/{ab['alpha0_vs_finch']['HE']['videos']} video HE và {ab['alpha0_vs_finch']['YTI-A']['identical_mof_videos']}/{ab['alpha0_vs_finch']['YTI-A']['videos']} video YTI-A. Trên HE, mỗi video có đúng một frame đặc trưng toàn 0 (nhóm đếm được 937 hàng 0 trên 937 video, chưa xác minh vị trí hay nguyên nhân). Với α = 0, frame này hoà tuyệt đối (W = 1) với mọi frame khác. Eq. 4 nối tất cả các hoà, nên $P_1$ chỉ có 1 cụm và Alg. 2 phải xuất phát từ N cụm đơn, trong khi FINCH phá hoà theo chỉ số nhỏ nhất. Đây là cơ chế nhóm xác định được và kiểm chứng bằng test (frame 0 làm $P_1$ sụp về 1 cụm khi α = 0). Nhóm chưa loại trừ các nguyên nhân khác cho 901 video còn lại không trùng FINCH. Quy tắc hoà của Eq. 4 có thể làm sụp phân cấp khi có frame suy biến."),
          ("table", "Ablation α (K chuẩn). ΔMoF: trung bình hiệu theo video so với α = 1. W/L/T: số video thắng/thua/hoà. Frag.: trung vị (#đoạn dự đoán / #đoạn GT). Seg.: độ dài đoạn dự đoán trung bình (frame).", ["Tập", "α", "MoF", "ΔMoF", "W/L/T", "p", "Frag.", "Seg."], abl_rows, "ablation"),
          ("fig", str(FIG / "ablation.png"), "MoF theo α trên HE và YTI-A. Đường chấm là FINCH, trùng với α = 0 trên YTI-A (Mệnh đề 2) nhưng không trùng trên HE.", "ablation"),
          ("fig", str(FIG / "abl_a1_better.png"), f"YTI-A {abl_a1_better}: video mà α = 1 tốt hơn α = 0 nhiều nhất (về MoF). Mỗi hàng là một giá trị α, xám = background.", "abl1", "wide"),
          ("fig", str(FIG / "abl_a0_better.png"), f"YTI-A {abl_a0_better}: video mà α = 0 tốt hơn α = 1 nhiều nhất, tức trường hợp hệ số thời gian gây hại.", "abl2", "wide"),
          ("h2", "Hiệu ứng ghép cặp và giới hạn suy luận"),
          ("p", f"Bài báo không có ablation theo số mũ α: so sánh \"có/không trọng số thời gian\" của nó chính là TW-FINCH so với FINCH (Bảng 7, Bảng 4) và các bảng Breakfast, mà nhóm không tái lập (ngoài phạm vi dữ liệu). Phép quét α ở trên do nhóm thêm vào, nên chỉ được diễn giải như phân tích độ nhạy. Bảng @tab:paired tổng hợp các hiệu ứng theo cặp trên cùng video: chênh lệch trung bình tính bằng điểm phần trăm, khoảng tin cậy 95% bootstrap (10 000 lần, seed 0), kiểm định Wilcoxon hai phía, số video thắng/thua/hoà và việc khoảng tin cậy có nằm trong biên tương đương ±1 điểm (biên mang tính minh hoạ, do nhóm chọn). Với Hollywood Extended, TW-FINCH hơn FINCH {f(PE('HE','TW-FINCH (avg K)','FINCH (avg K)').mean_diff_pp, 2)} điểm MoF, khoảng tin cậy [{f(PE('HE','TW-FINCH (avg K)','FINCH (avg K)').ci95_lo, 2)}; {f(PE('HE','TW-FINCH (avg K)','FINCH (avg K)').ci95_hi, 2)}] chứa 0 và p = {PE('HE','TW-FINCH (avg K)','FINCH (avg K)').wilcoxon_p:.2f}: **dữ liệu không đủ để khẳng định TW-FINCH hơn FINCH về MoF, và cũng không đủ để khẳng định hai phương pháp tương đương**, vì khoảng tin cậy rộng hơn ±1 điểm. Chênh lệch có ý nghĩa hơn ở NMI (+{f(PE('HE','TW-FINCH (avg K)','FINCH (avg K)','nmi').mean_diff_pp, 2)} điểm) và IoU, nhưng nhóm chưa tìm hiểu vì sao các metric cho kết luận khác nhau về MoF, và các p-value này không hiệu chỉnh đa so sánh. Trên HE, tách theo số nhãn GT của video, dấu của hiệu ứng đảo chiều (2 nhãn: {f(PE('HE','TW-FINCH (GT labels=2)','FINCH').mean_diff_pp, 2)}; 3 nhãn: +{f(PE('HE','TW-FINCH (GT labels=3)','FINCH').mean_diff_pp, 2)}). Đây là phân tích tách nhóm hậu nghiệm, không phải giả thuyết đặt trước."),
          ("table", "Hiệu ứng ghép cặp theo video (điểm %). CI: bootstrap 95%. W/L/T: video A thắng/thua/hoà B. ±1: CI nằm trong ±1 điểm (biên minh hoạ). Wilcoxon không hiệu chỉnh đa so sánh; p lớn không chứng minh tương đương.", ["Tập", "So sánh", "n", "Δ TB", "CI 95%", "p", "W/L/T", "±1"], pe_rows, "paired"),
          ("h2", "Độ nhạy với K và cấu trúc phân cấp trên dữ liệu thật"),
          ("p", "Notebook 05 dịch K chuẩn đi một lượng cố định và so TW-FINCH với FINCH (Bảng @tab:ksens). Cả bảng được báo cáo, không chọn K theo kết quả. Trên YTI-A, TW-FINCH vượt FINCH khi K bằng hoặc nhỏ hơn K chuẩn cộng 2, nhưng thấp hơn khi K lớn hơn K chuẩn 4 đơn vị. Trên HE, TW-FINCH vượt FINCH ở K = 2–4 và thấp hơn ở K ≥ 5. Cả hai phương pháp giảm MoF khi K tăng, và lợi thế của trọng số thời gian không còn khi bị chia quá nhỏ. Điều này nhất quán với việc bài báo chỉ ra MoF giảm còn 57.8 khi dùng K tối đa trên Breakfast (tr. 6), nhưng nhóm không kiểm tra Breakfast. Lưu ý MoF ở HE cao nhất tại K = 2, vì 60% frame là background nên ít cụm hơn thì dễ khớp hơn."),
          ("table", "Độ nhạy với K. ΔMoF = TW-FINCH − FINCH (điểm %).", ["Tập", "δ hoặc K", "TW-FINCH", "FINCH", "ΔMoF"], ks_rows, "ksens"),
          ("p", "Bảng @tab:hier thống kê phân cấp Alg. 1 trên dữ liệu thật. Giới hạn của Mệnh đề 1 ($C_{\\ell+1} \\le \\lfloor C_\\ell/2 \\rfloor$ và số mức không quá $\\lceil \\log_2 N \\rceil$) thoả trên mọi video. $P_1$ có khoảng 30% số frame làm cụm, gần với tỉ lệ 254/800 ≈ 0.32 trong ví dụ của bài báo (tr. 4), và phân cấp chỉ có 3–6 mức."),
          ("table", "Thống kê phân cấp (K không được dùng ở bước này).", ["Tập", "#video", "N TB", "|P1| TB", "|P1|/N", "#mức TB", "#mức max", "giảm ≥ 2×", "≤ ⌈log₂N⌉"], hier_rows, "hier"),
          ("p", f"Mệnh đề 3 được kiểm chứng trên dữ liệu thật (notebook 05, Bảng @tab:lag): với α ≥ 0.5, **mọi** cạnh 1-NN ở mức $P_1$ nối hai frame kề nhau (tỉ lệ độ trễ 1 thấp nhất qua các tập là {f(100*lag1_min,1)}% ở α = 1). $P_1$ vì thế là phân hoạch thành các đoạn liên tục, và tính liên tục thời gian mà bài báo khẳng định (tr. 4) xuất phát từ chính bước này. Ở α = 0, chỉ một phần cạnh nối frame kề (trên YTI-A: {f(100*float(lag[(lag.dataset=='YTI-A')&(lag.alpha==0)].frac_lag1.iloc[0]),1)}%, trên HE thấp hơn do các hoà của frame toàn 0). Các mức cao hơn dùng trung bình thời gian của cụm, nên cụm không còn bị buộc phải liên tục."),
          ("table", "Tỉ lệ cạnh 1-NN ở mức P1 theo độ trễ thời gian |i − j| (%).", ["Tập", "α", "#cạnh", "độ trễ = 1", "độ trễ ≤ 5", "trung vị"], lag_rows, "lag"),
          ("h2", "Tập dữ liệu mới: UCI Gesture Phase Segmentation"),
          ("p", "Tập này không xuất hiện trong bài báo. Nó gồm 7 chuỗi khớp xương Kinect (9 901 frame, 18 toạ độ) do Madeo và cộng sự công bố [@madeo; @wagner], mỗi frame gán một trong 5 pha: Rest, Preparation, Stroke, Hold, Retraction. Nhãn đơn lẻ \"Preparação\" trong b1 được chuẩn hoá thành Preparation. K = 5 cố định theo từ vựng pha. Khác với video hành động, mỗi pha **lặp lại hàng chục lần** trong một chuỗi, nên một cụm đúng nghĩa phải gồm nhiều đoạn rời nhau."),
          ("table", "Gesture (7 chuỗi, K = 5). Metric tính theo từng chuỗi, MoF theo frame.", ["Phương pháp", "MoF", "IoU", "F1", "NMI", "ARI"], g_rows, "gesture"),
          ("p", f"TW-FINCH ({f(float(g.loc['T09-GES-twfinch-avg','mof']))}) thua K-Means ({f(km_g[0])}) và FINCH ({f(float(g.loc['T09-GES-finch-avg','mof']))}). Tăng α làm kết quả tệ thêm (α = 2: {f(float(g.loc['T09-GES-twfinch-avg-a2','mof']))}). F1 biên (τ = 5 frame) của TW-FINCH là {f(gb.loc['twfinch','boundary_F1'],3)}, so với {f(gb.loc['kmeans','boundary_F1'],3)} của K-Means. Số đoạn dự đoán trung bình là {f(gb.loc['twfinch','segments_pred'],0)} so với {f(gb.loc['twfinch','segments_gt'],0)} đoạn GT. Hình @fig:gconf cho thấy ma trận nhầm lẫn của cả hai phương pháp đều phân tán, và TW-FINCH nhận diện Rest kém hơn K-Means (tỉ lệ đúng của pha Rest trong hình). Mã tác giả chỉ trùng {same_g[0]}/{same_g[1]} chuỗi trên cùng đầu vào. Nhóm so từng mức của phân cấp (so sánh phân hoạch bất biến theo hoán vị nhãn, mã tác giả chạy như hộp đen) trên ba chuỗi lệch (a3, b1, b3) và video HE 0910.all: **cả bốn ca lệch ngay từ mức** $P_1$, trước mọi bước tinh chỉnh (số cụm $P_1$ của mã tác giả / của nhóm: a3 {dvg['gesture/a3']['author_levels_counts'][0]}/{dvg['gesture/a3']['our_levels_counts'][0]}, b1 {dvg['gesture/b1']['author_levels_counts'][0]}/{dvg['gesture/b1']['our_levels_counts'][0]}, b3 {dvg['gesture/b3']['author_levels_counts'][0]}/{dvg['gesture/b3']['our_levels_counts'][0]}, HE 0910.all {dvg['Hollywood_extended/0910.all']['author_levels_counts'][0]}/{dvg['Hollywood_extended/0910.all']['our_levels_counts'][0]}). Đã **loại trừ** bằng thực nghiệm: (i) hoà: ba chuỗi Gesture không có hàng nào hoà tuyệt đối trong $W$, và chọn argmin đầu hay cuối đều cho cùng số cụm của nhóm; (ii) kiểu dữ liệu: mã tác giả cho cùng phân hoạch $P_1$ với đầu vào float32 và float64; (iii) tính ngẫu nhiên: hai lần chạy mã tác giả cho kết quả y hệt. Nhóm cũng thử 15 biến thể của $W$ (khoảng cách cosine/Euclid/L1 thô hoặc sau chuẩn hoá, cộng lệch thời gian) và không biến thể nào tái tạo được $P_1$ của mã tác giả. **Nguyên nhân thật chưa xác định**: nhóm không đọc mã tác giả theo quy ước dự án, nên không thể chỉ ra chỗ khác biệt; mọi lời giải thích còn lại là giả thuyết. **Giả thuyết, chưa kiểm chứng:** TW-FINCH ngầm giả định mỗi lớp xuất hiện thành vài khối liền mạch, nên có thể không phù hợp khi các pha lặp lại hàng chục lần. Kết quả thực nghiệm chỉ cho thấy TW-FINCH thấp hơn K-Means và FINCH trên tập này, chưa phân tách được nguyên nhân."),
          ("fig", str(FIG / "gesture_confusion.png"), "Gesture: ma trận nhầm lẫn (chuẩn hoá theo hàng) sau Hungarian từng chuỗi. Cột cuối là các cụm không được ghép.", "gconf", "wide"),
          ("fig", str(FIG / "gesture_timeline.png"), "Gesture, chuỗi a1 (K = 5): GT và dự đoán đã ánh xạ Hungarian. Dự đoán của TW-FINCH có ít đoạn hơn hẳn GT.", "gtl", "wide"),
          ("h2", "Thời gian chạy"),
          ("p", "Thời gian đo trên máy rảnh, một tiến trình, lấy trung vị của 3 lần chạy cho mỗi video (scripts/time_runtime.py). Đây là CPU cá nhân và NumPy, không so trực tiếp được với Table 8 của bài báo (khác phần cứng, khác tập dữ liệu)."),
          ("table", "Thời gian trung bình mỗi video (ms), K chuẩn, K-Means n_init = 10.", ["Tập", "frame/video", "Equal Split", "K-Means", "FINCH", "TW-FINCH"], rt_rows, "runtime"),
          ("h2", "Tổng hợp các tuyên bố được kiểm tra"),
          ("table", "Từng tuyên bố của bài báo và bằng chứng của nhóm. Nhãn mô tả, không phải ngưỡng đạt: *khớp gần* nghĩa là |Δ| tương đối nhỏ hơn khoảng 6%.", ["Tuyên bố (bài báo)", "Bằng chứng của nhóm", "Kết luận"], [
              ["TW-FINCH trên HE: MoF 55.0, IoU 35.0", f"MoF {f(H('T06-HE-twfinch-avg'))}, IoU {f(H('T06-HE-twfinch-avg','iou'))} (metric của driver: {f(agree_he['author_style_metrics_ours_avgK']['mof_a'])}/{f(agree_he['author_style_metrics_ours_avgK']['iou_a'])})", "khớp gần"],
              ["Trên HE TW-FINCH thấp hơn FINCH (Table 7)", f"thắng/thua/hoà {pair_he['wins']}/{pair_he['losses']}/{pair_he['ties']}, p = {pair_he['wilcoxon_p']:.2f}", "không tái lập dấu; không có ý nghĩa thống kê"],
              ["YTI: MoF 56.7 (loại 75% background)", f"MoF {f(Y(ya,'T07-YTI-A-twfinch-avg'))}", "khớp gần"],
              ["YTI: giữ toàn bộ background, MoF 43.4", f"MoF {f(Y(yb,'T07-YTI-B-twfinch-avg'))}", "khớp gần"],
              ["YTI: TW-FINCH > FINCH > K-Means > Equal Split", f"TW-FINCH {f(Y(ya,'T07-YTI-A-twfinch-avg'))} > FINCH {f(Y(ya,'T07-YTI-A-finch-avg'))} > K-Means {f(km_ya[0])} > Equal Split {f(Y(ya,'T07-YTI-A-equal_split-avg'))}", "tái lập thứ hạng; biên độ và giá trị baseline lệch lớn"],
              ["K = gt/video tốt hơn K chuẩn", f"HE {f(H('T06-HE-twfinch-gt'))} so với {f(H('T06-HE-twfinch-avg'))}; YTI-A {f(Y(ya,'T07-YTI-A-twfinch-gt'))} so với {f(Y(ya,'T07-YTI-A-twfinch-avg'))}", "tái lập"],
              ["Không cần huấn luyện, mỗi video ≈ 0.16 s", f"≈ {he_tw_ms:.0f} ms/video HE trên CPU cá nhân", "khớp về bậc; phần cứng khác"],
              ["Thuật toán mô tả đủ để cài đặt", f"phân hoạch trùng mã tác giả ở {agree_he['identical_partitions_avgK']}/{agree_he['videos']} video HE", "tái lập"],
              ["Hoàn toàn không giám sát", "K lấy từ nhãn activity hoặc nhãn video; lọc background YTI dùng nhãn", "chỉ đúng một phần"]], "claims"),
          ("h2", "Sai lệch so với bài báo và các mối đe doạ tính hợp lệ"),
          ("ul", ["*Sai lệch đã khai báo:* loại cột chỉ số frame (HE), cắt độ dài khi lệch (HE), 149 thay vì 150 video (YTI), cách chọn frame background ngẫu nhiên (YTI), cách hiểu dòng 7 của Alg. 2, nối mọi giá trị hoà ở Eq. 4, loại tự liên kết tường minh.",
                  "*Định nghĩa metric:* F1 và IoU của bài báo không được định nghĩa. Nhóm báo cả định nghĩa riêng lẫn định nghĩa quan sát được từ driver tác giả, và không gộp hai loại khi so sánh.",
                  "*Baseline:* FINCH là bản cài đặt của nhóm (cosine), trùng với FINCH của tác giả trên cùng đầu vào. K-Means dùng scikit-learn với n_init = 10. Cả hai có thể khác với cấu hình bài báo đã dùng (không được nêu).",
                  "*Phạm vi:* Breakfast, 50Salads và MPII (Table 3, 5, 6) không được chạy. Đây là phạm vi cốt lõi đã khai báo: Table 7, Table 4 cùng phân tích background, ablation và tập mới.",
                  "*Môi trường:* Windows 11, Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0. Thời gian chạy đo trên CPU cá nhân, không so trực tiếp được với Table 8."])]

    # ---------------- VI
    B += [("h1", "Kết luận"),
          ("p", f"Nhóm đã tái lập TW-FINCH từ bài báo và xác nhận rằng thuật toán được mô tả đủ rõ: một bản cài đặt độc lập cho phân hoạch trùng với mã tác giả trên gần như mọi video. Các số liệu chính của Table 7 (HE) được tái lập trong khoảng vài điểm phần trăm, và gần như khớp khi dùng cùng cách tổng hợp metric với driver tác giả. Trên YTI, TW-FINCH đạt MoF gần giá trị của bài báo (57.8 so với 56.7 ở giao thức A), và vẫn cao hơn FINCH và K-Means, nhưng với biên độ nhỏ hơn nhiều so với Table 4 vì các baseline của nhóm mạnh hơn baseline được báo cáo (Equal Split 50.2 so với 30.2); nhóm không giải thích được chênh lệch này. Ablation α xác nhận đóng góp cốt lõi, trọng số thời gian, đúng như tuyên bố trên video nhiều hành động (YTI). Đồng thời nó cho thấy lợi ích trên HE nhỏ hơn nhiều, và chỉ ra α = 0 trùng FINCH khi không có hoà. Thực nghiệm trên Gesture chỉ ra giới hạn chuyển giao: khi các lớp lặp lại theo chu kỳ, trọng số thời gian gây hại."),
          ("p", "**Khó khăn:** bài báo không định nghĩa F1/IoU, không nêu chi tiết lọc background và K, dữ liệu có lỗi căn chỉnh, và driver Python của tác giả không chạy được ở HEAD. **Hướng tiếp theo:** chạy Breakfast/50Salads/MPII, thử trọng số thời gian thích nghi và chọn mức không dùng nhãn (Mục IV-E).")]

    meta["appendix"] = [
        ("h1", "Bảng đối chiếu đầy đủ"),
        ("p", "Mọi dòng đối chiếu, gồm cả các dòng chạy bằng mã tác giả (author) trên cùng đầu vào. Dòng F1 không so sánh được trực tiếp vì định nghĩa F1 của bài báo không được công bố."),
        ("table", "Đối chiếu đầy đủ HE và YTI (đơn vị %).", ["Tập", "Cấu hình", "Metric", "Ours", "Bài báo", "|Δ|", "Rel.%"],
         recon_rows(rhe, ("iou", "mof"), "HE") + recon_rows(ry, ("f1", "mof"), "YTI"), "reconfull"),
    ]
    return meta, B, REFS
