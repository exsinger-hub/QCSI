"""Regenerate the paper's quantitative figures from the frozen results in results/.

    python -m reproduce.make_figures                    # all main-text data figures
    python -m reproduce.make_figures --figure fig_sar_curve

Writes PDF/PNG (and a JSON with the plotted statistics) to outputs/figures/.
Figures are drawn at final print size: single column 3.25 in, full width 6.875 in.
Qualitative image galleries need the datasets and are not regenerated here.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "outputs/figures"
# Original experiment file names -> files under results/.

# Palette: teal favors deletion, coral favors retention; slate for secondary series.
BLUE, ROSE, GREY, INK = "#1F8A85", "#D2604F", "#4A5A6B", "#2B2B2B"
HDR_BLUE, HDR_ROSE = "#D6EFEB", "#F9DCD3"  # decision-region tints
COL_W, TEXT_W = 3.25, 6.875  # CVPR column and text width (inches)

plt.style.use(Path(__file__).with_name("figure.mplstyle"))
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.labelcolor": INK, "mathtext.fontset": "stix",
    "xtick.color": GREY, "ytick.color": GREY, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.axisbelow": True, "savefig.bbox": None,
})


def results_path(name):
    path = Path(name)
    return path if path.is_absolute() else RESULTS / str(name).replace("\\", "/")


def load(name):
    p = results_path(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read_csv(name):
    with results_path(name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def signed(x, digits=3):
    return f"{x:+.{digits}f}".replace("-", "−")


def save_figure(fig, name, sources, statistics=None):
    """Keep print dimensions fixed; export vector text and a reproducibility sidecar."""
    # The floor includes ticks, image headers, annotations, and mathtext labels.
    from matplotlib.text import Text
    fig.canvas.draw()
    artists = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    if any(t.get_fontsize() < 7.5 for t in artists):
        raise ValueError(f"{name}: text below the print-size font floor")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    sidecar = {"figure": name, "size_inches": list(map(float, fig.get_size_inches())),
               "sources": sorted(str(results_path(x).relative_to(ROOT)).replace("\\", "/") for x in sources),
               "statistics": statistics}
    (OUT / f"{name}.json").write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plt.close(fig)


def zero_line(ax, vertical=False):
    (ax.axvline if vertical else ax.axhline)(0, color="#4D4D4D", lw=0.7, ls=(0, (2, 2)), zorder=1)


def panel_label(ax, letter, name):
    """Centred panel title with a bold (a) label."""
    ax.set_title(f"$\\bf{{({letter})}}$ {name}", fontsize=8, color=INK, pad=4)


# ----------------------------------------------------------------------------------- Figure 1: forest
def forest_rows():
    A = load("mria/masked_results.json")["results"]
    B = load("mria/summary_sweep.json")["cells"]
    sar = load("sar_results.json")
    rows = []  # (label, mean, lo, hi, style); style "group" rows are italic group headers
    rows.append(("MRI-A (set synthesizer)", None, None, None, "group"))
    o = A["oracle_deletion_core_k3"]["ssim_brain_sharedmask"]
    rows.append(("Swap / misregistration", o["estimate"], *o["ci95"], "brain"))
    rows.append(("CodeBrain", None, None, None, "group"))
    for fam, lab in (("resolution", "Resolution loss"), ("ghost", "Ghosting"), ("motion", "Motion"),
                     ("noise", "Noise"), ("bias", "Bias field")):
        m = B[f"{fam}_position0_severity1.0"]["metrics"]["masked_ssim"]
        rows.append((lab, m["mean"], *m["patient_bootstrap_95_ci"], "brain"))
    w = B["noise_position0_severity1.0"]["metrics"]["ssim"]
    rows.append(("Noise, whole image", w["mean"], *w["patient_bootstrap_95_ci"], "whole"))
    if sar and "E1_opt_deletion_dssim_highcloud" in sar:
        e = sar["E1_opt_deletion_dssim_highcloud"]
        rows.append(("SAR-optical (SEN12MS-CR)", None, None, None, "group"))
        rows.append(("Cloudy optical, high cloud", e["mean"], *e["ci"], "roi"))
    return rows


def draw_forest(ax, rows):
    """Forest plot: labels | interval plot | printed estimate column.
    The axes should be ~1.46 in wide with ~1.32 in of label space on its left."""
    xmin, xmax = -0.045, 0.092
    for i, (lab, m, lo, hi, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        if kind == "group":
            continue
        if kind == "whole":  # off-scale contrast row: dashed lead to a hollow arrow at the clip edge
            ax.plot([0, xmax * 0.92], [y, y], color=GREY, lw=1.0, ls=(0, (3, 2)), zorder=2)
            ax.plot([xmax * 0.95], [y], marker=">", ms=5, mfc="white", mec=GREY, mew=1.0, ls="none", zorder=3)
            txt, col = f"{m:+.3f}".replace("-", "−"), GREY
        else:
            c = BLUE if m > 0 else ROSE
            ax.plot([lo, hi], [y, y], color=c, lw=1.4, solid_capstyle="butt", zorder=2)
            ax.plot([m], [y], marker="o" if m > 0 else "s", ms=4.0, color=c, zorder=3)
            txt, col = f"{m:+.3f}".replace("-", "−"), INK
        ax.text(1.03, y, txt, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, color=col)
    zero_line(ax, vertical=True)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] if r[4] != "group" else "" for r in rows][::-1])
    for y_, (t, r) in enumerate(zip(ax.get_yticklabels(), rows[::-1])):
        t.set_position((0, y_))
        if r[4] == "group":  # italic group header, drawn left-aligned at the figure margin
            t.set_text("")
            ax.text(-0.84, t.get_position()[1], r[0], transform=ax.get_yaxis_transform(), ha="left",
                    va="center", fontsize=7.5, style="italic", color=INK)
        elif r[4] == "whole":
            t.set_style("italic")
            t.set_color(GREY)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks([0, 0.04, 0.08])
    ax.set_xticklabels(["0", ".04", ".08"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(r"$\Delta$SSIM (delete $-$ keep)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.text(-0.003, 1.01, "\u2190 keep", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
            fontsize=7.5, color=ROSE)
    ax.text(0.003, 1.01, "delete \u2192", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
            fontsize=7.5, color=BLUE)


def fig_teaser():
    """Single-column forest (kept for reference)."""
    rows = forest_rows()
    fig = plt.figure(figsize=(COL_W, 0.19 * len(rows) + 0.62))
    ax = fig.add_axes([0.405, 0.22, 0.45, 0.70])
    draw_forest(ax, rows)
    fig.savefig(OUT / "fig_teaser.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------- image helpers
FIGDATA = ROOT / "data/figdata"  # qualitative image arrays (not distributed)


def show(ax, img, vmax=None, frame=None, title=None, below=None, below_color=INK):
    import numpy as np
    v = vmax if vmax is not None else float(np.percentile(img, 99.5))
    ax.imshow(img, cmap="gray", vmin=0, vmax=max(v, 1e-6), interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(frame is not None)
        if frame is not None:
            sp.set_color(frame)
            sp.set_linewidth(1.8)
    if title:
        ax.set_title(title, fontsize=7.5, color=INK, pad=2.5)
    if below:
        ax.text(0.5, -0.04, below, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=below_color)


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("rose_white_blue", [ROSE, "#FFFFFF", BLUE])


def crop_box(mask, pad=6):
    import numpy as np
    ys, xs = np.where(mask > 0)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, mask.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, mask.shape[1])
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = max(cy - side // 2, 0), max(cx - side // 2, 0)
    return slice(y0, min(y0 + side, mask.shape[0])), slice(x0, min(x0 + side, mask.shape[1]))


# ----------------------------------------------------------------------------------- Figure 1 (full width)
def fig_teaser_full():
    """One row of measured images beside five source-grounded intervention effects."""
    qual = "figdata/mria_qual/mria_qual_subject_swap"
    d = np.load(results_path(qual + ".npz"))
    meta = load(qual + ".json")
    M = meta["metrics"]
    ys, xs = crop_box(d["brain_mask"])
    vmax = float(np.percentile(d["target"][d["brain_mask"] > 0], 99.5))
    H = 1.82
    fig = plt.figure(figsize=(TEXT_W, H))
    tile, gap, x0, bottom = 0.75, 0.07, 0.03, 0.48
    bad_idx, = np.flatnonzero(d["source_is_corrupted"])
    bad_role = str(d["source_roles"][bad_idx])[:2].upper() + str(d["source_roles"][bad_idx])[2:]
    specs = [(d["sources"][bad_idx], f"Swapped {bad_role}", None, ROSE),
             (d["keep_all"], "Keep all", "keep_all", None),
             (d["removal"], "Remove", "removal", BLUE),
             (d["zero_fill"], "Zero-fill", "zero_fill", GREY)]
    for j, (im, title, key, frame) in enumerate(specs):
        ax = fig.add_axes([(x0 + j * (tile + gap)) / TEXT_W, bottom / H, tile / TEXT_W, tile / H])
        show(ax, im[ys, xs], vmax=vmax if key else float(np.percentile(im, 99.5)), frame=frame)
        ax.set_title(title, fontsize=8, pad=4)
        ax.text(0.5, -0.07, "input" if key is None else f"{M[key]['brain_ssim']:.3f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8,
                color=BLUE if key == "removal" else ROSE if key == "zero_fill" else INK)
    fig.text(1.635 / TEXT_W, (H - 0.07) / H, r"$\bf{(a)}$ Appearance is not value",
             ha="center", va="top", fontsize=8)
    fig.text(1.635 / TEXT_W, 0.16 / H, "Same frozen model · output brain SSIM",
             ha="center", va="center", fontsize=8, color=INK)

    A = load("mria/masked_results.json")["results"]
    B = load("mria/summary_sweep.json")["cells"]
    sar = load("sar_results.json")["E1_opt_deletion_dssim_highcloud"]
    rows = []
    for label, r in [("MRI-A: remove swap", A["per_family_deletion"]["subject_swap"]["ssim_brain_sharedmask"]),
                     ("MRI-A: add clean", A["clean_source_addition_core_k3"]["ssim_brain_sharedmask"])]:
        rows.append((label, r["estimate"], *r["ci95"]))
    for fam, label in [("ghost", "CodeBrain: remove ghost"), ("noise", "CodeBrain: remove noise")]:
        r = B[f"{fam}_position0_severity1.0"]["metrics"]["masked_ssim"]
        rows.append((label, r["mean"], *r["patient_bootstrap_95_ci"]))
    rows.append(("SAR: remove optical", sar["mean"], *sar["ci"]))
    ax = fig.add_axes([5.08 / TEXT_W, 0.47 / H, 1.19 / TEXT_W, 1.02 / H])
    for i, (label, mean, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        color = BLUE if mean > 0 else ROSE
        ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="o" if mean > 0 else "s",
                    color=color, ms=4, elinewidth=1.2, capsize=2)
        ax.text(1.09, y, signed(mean), transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8, color=color)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(-0.045, 0.095)
    ax.set_xticks([-0.04, 0, 0.04, 0.08], ["−.04", "0", ".04", ".08"])
    zero_line(ax, vertical=True)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(r"$\Delta$SSIM vs. reference", labelpad=2)
    fig.text(5.12 / TEXT_W, (H - 0.07) / H, r"$\bf{(b)}$ Source value is two-sided",
             ha="center", va="top", fontsize=8)
    save_figure(fig, "fig_teaser_full", [qual + ".npz", qual + ".json", "mria/masked_results.json",
                                        "mria/summary_sweep.json", "sar_results.json"],
                {"case_id": meta["case_id"], "case_metrics": M, "forest_rows": rows,
                 "unit": "patient (MRI), ROI (SAR); 95% bootstrap intervals"})


# ----------------------------------------------------------------------------------- noise case (full width)
def fig_noise_case():
    import numpy as np
    d = np.load(FIGDATA / "codebrain_qual/codebrain_noise_case.npz")
    meta = json.loads((FIGDATA / "codebrain_qual/codebrain_noise_case.json").read_text())
    M = meta["metrics"]
    mask = d["brain_mask"] > 0
    ys, xs = crop_box(d["brain_mask"], pad=14)
    vmax = float(np.percentile(d["target"][mask], 99.5))
    H = 1.62
    fig = plt.figure(figsize=(TEXT_W, H))
    tile, gap, x0 = 0.92, 0.16, 0.06
    bottom = 0.36

    def ax_at(i):
        return fig.add_axes([(x0 + i * (tile + gap)) / TEXT_W, bottom / H, tile / TEXT_W, tile / H])

    show(ax_at(0), d["corrupted_noisy_input"][ys, xs], vmax=float(np.percentile(d["corrupted_noisy_input"], 99.5)),
         frame=ROSE, title="noisy T1n")
    show(ax_at(1), d["target"][ys, xs], vmax=vmax, title="target")
    sw = lambda k: f"image {M[k]['whole_ssim']:.3f}\nbrain {M[k]['brain_ssim']:.3f}"  # noqa: E731
    show(ax_at(2), d["keep_output"][ys, xs], vmax=vmax, title="keep all", below=sw("keep"))
    show(ax_at(3), d["drop_output"][ys, xs], vmax=vmax, frame=BLUE, title="delete T1n", below=sw("drop"))
    dmap = (d["ssim_drop"] - d["ssim_keep"])
    lim = float(np.percentile(np.abs(dmap), 98))
    ax = ax_at(4)
    ax.imshow(dmap[ys, xs], cmap=diverging_cmap(), vmin=-lim, vmax=lim, interpolation="nearest")
    # Brain outline as boundary pixels (contourpy is unavailable in this environment).
    m = mask[ys, xs]
    inner = m.copy()
    for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        inner &= np.roll(m, sh, axis=(0, 1))
    edge = m & ~inner
    overlay = np.zeros(m.shape + (4,))
    overlay[edge] = (0.17, 0.17, 0.17, 1.0)
    ax.imshow(overlay, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(r"$\Delta$SSIM map", fontsize=7.5, color=INK, pad=2.5)
    ax.text(0.5, -0.04, "blue: gain, rose: loss\n(line: brain)", transform=ax.transAxes, ha="center",
            va="top", fontsize=7.5, color=INK)
    # Right: the per-case verdicts as two bars
    bx = fig.add_axes([(x0 + 5 * (tile + gap) + 0.46) / TEXT_W, bottom / H, 0.82 / TEXT_W, tile / H])
    vals = [meta["deltas"]["d_whole"], meta["deltas"]["d_brain"]]
    bx.barh([1, 0], vals, color=[GREY, ROSE], height=0.55)
    bx.set_yticks([1, 0])
    bx.set_yticklabels(["image", "brain"])
    zero_line(bx, vertical=True)
    bx.set_xlabel(r"$\Delta$SSIM", labelpad=1)
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="y", visible=False)
    for yv, v in zip([1, 0], vals):
        bx.text(max(v, 0) + 0.012, yv, f"{v:+.3f}".replace("-", "\u2212"), va="center", ha="left",
                fontsize=7.5, color=ROSE if v < 0 else INK, fontweight="bold" if v < 0 else "normal")
    bx.set_xlim(-0.04, 0.30)
    bx.set_xticks([0, 0.1, 0.2])
    bx.set_xticklabels(["0", ".1", ".2"])
    bx.set_title("verdict", fontsize=7.5, color=INK, pad=2.5)
    fig.savefig(OUT / "fig_noise_case.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------------- removal vs zero-fill
MRI_FAMILIES = [("subject_swap", "Subject swap"), ("misregistration", "Misregistration"),
                ("regional_dropout", "Reg. dropout"), ("motion", "Motion"),
                ("noise", "Noise"), ("bias", "Bias field")]


def clean_removal_summary():
    """Pool clean sources within patient, preserving the recorded family frequencies.

    Cross-check the compact patient CSV against the full source CSV. Bootstrap patients
    within cohort using the stored seed/draw count, paired for U and Z. No source is
    treated as an independent replicate. The six corrupted-family CIs are NOT recomputed.
    """
    rows = read_csv("figures/removal_zerofill_sources.csv")
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["patient"], r["family"], r["is_corrupted"].lower())].append(
            [float(r["U_brain"]), float(r["Z_brain"])])
    patient_rows = read_csv("figures/removal_zerofill_patient_means.csv")
    assert len(patient_rows) == len(grouped)
    clean = defaultdict(list)
    weights = defaultdict(list)
    for r in patient_rows:
        key = (r["patient"], r["family"], r["is_corrupted"].lower())
        mean = np.array([float(r["U_brain"]), float(r["Z_brain"])])
        np.testing.assert_allclose(mean, np.mean(grouped[key], axis=0), atol=1e-12, rtol=0)
        if key[2] == "false":
            clean[key[0]].append(mean)
            weights[key[0]].append(len(grouped[key]))
    recorded = load("mria/lattice_summary.json")["analyses"]["A_removal_vs_zero_fill"]["corrupted_source_means"]
    for family, _ in MRI_FAMILIES:
        values = [[float(r["U_brain"]), float(r["Z_brain"])] for r in patient_rows
                  if r["family"] == family and r["is_corrupted"].lower() == "true"]
        np.testing.assert_allclose(np.mean(values, axis=0), [recorded[family][k]["mean"] for k in ("U", "Z")],
                                   atol=1e-12, rtol=0)
    ids = sorted(clean)
    means = np.array([np.average(clean[p], axis=0, weights=weights[p]) for p in ids])
    cohorts = sorted({p.split("-")[1] for p in ids})
    boot = load("mria/masked_results.json")["bootstrap"]
    rng = np.random.default_rng(boot["seed"])
    samples, centers = [], []
    for cohort in cohorts:
        x = means[[p.split("-")[1] == cohort for p in ids]]
        samples.append(x[rng.integers(0, len(x), size=(boot["draws"], len(x)))].mean(axis=1))
        centers.append(x.mean(axis=0))
    center = np.mean(centers, axis=0)
    ci = np.percentile(np.mean(samples, axis=0), [2.5, 97.5], axis=0)
    summary = {key: {"mean": float(center[j]), "ci95": ci[:, j].tolist()} for j, key in enumerate(("U", "Z"))}
    audit = {"patient_ids": ids, "patient_means_U_Z": means.tolist(), "cohorts": cohorts,
             "bootstrap": boot, "weighting": "source-frequency weighted within patient; equal cohort means",
             "n_clean_sources": sum(sum(weights[p]) for p in ids)}
    return summary, audit


def paired_utility_rows(ax, rows):
    for y, (label, pair) in zip(range(len(rows) - 1, -1, -1), rows):
        ax.plot([pair["U"]["mean"], pair["Z"]["mean"]], [y, y], color="#BBBBBB", lw=0.9, zorder=1)
        for key, color, marker in [("U", BLUE, "o"), ("Z", ROSE, "s")]:
            r = pair[key]
            mean, (lo, hi) = r["mean"], r["ci95"]
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt=marker, color=color,
                        ms=4, capsize=2, elinewidth=1.1, zorder=3)
            close_pair = abs(pair["U"]["mean"] - pair["Z"]["mean"]) < 0.095
            offset = (4 if key == "U" else -4) if close_pair else 0
            ax.annotate(signed(mean), (mean, y), xytext=(offset, 5), textcoords="offset points",
                        ha="center", va="bottom", color=color, fontsize=8,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.2))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_ylim(-0.45, len(rows) - 0.15)
    ax.set_xlim(-0.30, 0.105)
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1], ["−.3", "−.2", "−.1", "0", ".1"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    zero_line(ax, vertical=True)


def fig_removal_scatter():
    """Family-level paired estimates; filename retained for manuscript compatibility."""
    summary = load("mria/lattice_summary.json")
    A = summary["analyses"]["A_removal_vs_zero_fill"]
    clean, audit = clean_removal_summary()
    mri_rows = [(label, A["corrupted_source_means"][key]) for key, label in MRI_FAMILIES]
    mri_rows.append(("Clean sources", clean))
    sar = load("sar_zerofill.json")
    sar_rows = []
    for key, label in [("optical_all", "Optical"), ("sar_all", "SAR")]:
        sar_rows.append((label, {k: {"mean": sar[key][field]["mean"], "ci95": sar[key][field]["ci"]}
                                for k, field in [("U", "removal_dssim"), ("Z", "zerofill_dssim")]}))
    W, H = COL_W, 3.50
    fig = plt.figure(figsize=(W, H))
    fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, lw=1, ms=4, label="Removal"),
                        Line2D([], [], marker="s", color=ROSE, lw=1, ms=4, label="Zero-fill")],
               loc="upper center", bbox_to_anchor=(0.58, 1.0), ncol=2, columnspacing=1.4, handlelength=1.5)
    a = fig.add_axes([1.02 / W, 1.29 / H, 2.15 / W, 1.72 / H])
    b = fig.add_axes([1.02 / W, 0.41 / H, 2.15 / W, 0.48 / H])
    paired_utility_rows(a, mri_rows)
    paired_utility_rows(b, sar_rows)
    a.tick_params(axis="x", bottom=False, labelbottom=False)
    a.spines["bottom"].set_visible(False)
    fig.text(0.5, 3.15 / H, r"$\bf{(a)}$ MRI-A · brain SSIM", ha="center", va="center", fontsize=8)
    fig.text(0.5, 1.02 / H, r"$\bf{(b)}$ SAR–optical · all patches", ha="center", va="center", fontsize=8)
    agreement, rho = A["sign_agreement"]["overall"]["fraction"], A["spearman"]["overall"]["rho"]
    fig.text(0.5, 1.17 / H, f"Sign agreement {agreement:.2f} · Spearman ρ {rho:.2f}",
             ha="center", va="center", fontsize=8, color=INK)
    b.set_xlabel(r"Utility ($\Delta$SSIM vs. keep-all)", labelpad=2)
    save_figure(fig, "fig_removal_scatter",
                ["mria/lattice_summary.json", "mria/masked_results.json", "sar_zerofill.json",
                 "figures/removal_zerofill_sources.csv", "figures/removal_zerofill_patient_means.csv"],
                {"MRI_rows": mri_rows, "SAR_rows": sar_rows, "clean_sources": audit,
                 "sign_agreement_all_sources": agreement, "spearman_all_sources": rho,
                 "MRI_patients": summary["counts"]["patients"], "SAR_ROIs": sar["optical_all"]["removal_dssim"]["n_roi"]})


# ----------------------------------------------------------------------------------- Stage-B unary scores
def fig_utility_sources():
    thr = load("figures/utility_threshold.json")["threshold"]
    rows = read_csv("figures/utility_sources.csv")
    groups = [("noise", "noise"), ("motion", "motion"), ("bias", "bias field")]
    data, labels = [], []
    for fam, lab in groups:
        v = [float(r["u_i"]) for r in rows if r["condition_role"] == "all_bad" and r["K"] == "3"
             and r["source_family"] == fam]
        data.append(np.array(v))
        labels.append(lab)
    clean = np.array([float(r["u_i"]) for r in rows if r["condition_role"] == "clean"])
    data.append(clean)
    labels.append("clean source")
    fig, ax = plt.subplots(figsize=(COL_W, 1.94))
    fig.subplots_adjust(left=0.285, right=0.83, bottom=0.26, top=0.77)
    pos = list(range(len(data)))[::-1]
    statistics = {}
    for p, v, lab in zip(pos, data, labels):
        c = GREY if lab == "clean source" else (ROSE if lab == "bias field" else BLUE)
        q = np.percentile(v, [5, 25, 50, 75, 95])
        ax.plot([q[0], q[4]], [p, p], color=c, lw=1.0)
        ax.add_patch(plt.Rectangle((q[1], p - 0.22), q[3] - q[1], 0.44, facecolor=c, alpha=0.35, edgecolor=c,
                                   lw=1.0))
        ax.plot([q[2], q[2]], [p - 0.22, p + 0.22], color=c, lw=1.8)
        frac = float((v >= thr).mean())
        statistics[lab] = {"n_sources": len(v), "q05_q25_q50_q75_q95": q.tolist(), "fraction_above": frac}
        ax.text(1.02, p, f"{100 * frac:.1f}%", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=8, color=c, fontweight="bold" if lab == "bias field" else "normal")
    ax.axvline(thr, color=INK, lw=1.0, ls=(0, (3, 2)))
    fig.text(0.5, 0.94, r"Abstain only if every $u_i\geq\theta$" + f"; θ = {thr:.2f}",
             fontsize=8, color=INK, va="top", ha="center")
    ax.set_xscale("log")
    ax.set_yticks(pos)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Unary score $u_i$ (log scale)", labelpad=2)
    ax.set_ylim(-0.6, len(data) - 0.4)
    ax.spines["left"].set_visible(False)
    ax.text(1.02, 1.06, r"$\geq\theta$", transform=ax.transAxes, fontsize=8, ha="left")
    save_figure(fig, "fig_utility_sources", ["figures/utility_threshold.json", "figures/utility_sources.csv"],
                {"threshold": thr, "groups": statistics,
                 "unit": "source scores in all-corrupted K=3 validation cases; pooled K=2/3 clean reference"})


# ----------------------------------------------------------------------------------- Figure 2: severity
def fig_severity():
    B = load("mria/summary_sweep.json")["cells"]
    A = load("mria/lattice_summary.json")["analyses"]["D_severity_curves"]["curves"]
    fams = [("ghost", "Ghosting"), ("resolution", "Resolution loss"), ("motion", "Motion"), ("noise", "Noise"),
            ("bias", "Bias field")]
    fig, axes = plt.subplots(1, 5, figsize=(TEXT_W, 2.45))
    for k, (ax, (fam, name)) in enumerate(zip(axes, fams)):
        _sev_panel(ax, fam, B, A)
        panel_label(ax, "abcde"[k], name)
    _sev_annotate(axes)
    fig.legend(handles=_sev_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.4,
               columnspacing=2.0, fontsize=8)
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig_severity.pdf")
    plt.close(fig)


SEV_FAMS = [("ghost", "Ghosting"), ("resolution", "Resolution loss"), ("motion", "Motion"), ("noise", "Noise"),
            ("bias", "Bias field")]


def _sev_handles():
    return [Line2D([], [], color=BLUE, lw=1.9, marker="o", ms=4.8, label="CodeBrain, brain"),
            Line2D([], [], color=ROSE, lw=1.9, marker="^", ms=5.2, label="MRI-A (set synthesizer), brain"),
            Line2D([], [], color=GREY, lw=1.1, ls=(0, (3, 2)), marker="o", ms=4.0, mfc="white",
                   label="CodeBrain, whole image")]


def _sev_annotate(axes):
    axes[0].set_ylabel(r"$\Delta$SSIM (delete $-$ keep)")
    axes[1].text(0.05, 0.95, "delete helps", transform=axes[1].transAxes, ha="left", va="top", fontsize=7.5,
                 color=BLUE, fontweight="bold")
    axes[2].text(0.96, 0.04, "keep helps", transform=axes[2].transAxes, ha="right", va="bottom", fontsize=7.5,
                 color=ROSE, fontweight="bold")
    nz = axes[3]  # the key reversal: whole image says delete, the brain says keep
    cell = load("mria/summary_sweep.json")["cells"]["noise_position0_severity1.0"]
    nz.annotate("whole image:\ndelete", xy=(cell["corruption_severity"], cell["metrics"]["ssim"]["mean"]),
                xytext=(0.42, 0.76), textcoords="axes fraction", fontsize=8, color="#5A5A5A",
                ha="center", arrowprops=dict(arrowstyle="-|>", color="#5A5A5A", lw=0.8))
    nz.annotate("brain: keep", xy=(cell["corruption_severity"], cell["metrics"]["masked_ssim"]["mean"]),
                xytext=(0.53, 0.36), textcoords="axes fraction", fontsize=8, color=BLUE, ha="center",
                fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.8))


def _sev_panel(ax, fam, B, A):
    cells = sorted((c for c in B.values() if c["family"] == fam and c["corruption_position"] == 0),
                   key=lambda c: c["corruption_severity"])
    sv = [c["corruption_severity"] for c in cells]

    def series(metric):
        m = [c["metrics"][metric]["mean"] for c in cells]
        ci = [c["metrics"][metric]["patient_bootstrap_95_ci"] for c in cells]
        return m, [x - a for x, (a, b) in zip(m, ci)], [b - x for x, (a, b) in zip(m, ci)]

    m, el, eh = series("ssim")
    ax.errorbar(sv, m, yerr=[el, eh], color=GREY, lw=1.1, ls=(0, (3, 2)), marker="o", ms=4.0, mfc="white",
                capsize=2, elinewidth=0.8, zorder=2)
    m, el, eh = series("masked_ssim")
    ax.errorbar(sv, m, yerr=[el, eh], color=BLUE, lw=1.9, marker="o", ms=4.8, capsize=2, elinewidth=0.9,
                zorder=4)
    if fam in A:
        pts = sorted((float(s), v["ssim_brain"]) for s, v in A[fam].items() if v and v.get("ssim_brain"))
        xs = [p[0] for p in pts]
        ms_ = [p[1]["mean"] for p in pts]
        ax.errorbar(xs, ms_, yerr=[[x - p[1]["ci95"][0] for x, p in zip(ms_, pts)],
                                   [p[1]["ci95"][1] - x for x, p in zip(ms_, pts)]],
                    color=ROSE, lw=1.9, marker="^", ms=5.2, capsize=2, elinewidth=0.9, zorder=3)
    ax.set_xlim(0.12, 1.13)
    ax.set_xticks([0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([".25", ".5", ".75", "1"])
    ax.set_xlabel("corruption severity")
    lo, hi = ax.get_ylim()
    lo, hi = min(lo, -0.006), max(hi, 0.006)
    ax.set_ylim(lo, hi)
    # Decision regions: above zero deletion helps, below zero the input is worth keeping.
    ax.axhspan(0, hi, color=HDR_BLUE, alpha=0.55, zorder=0, lw=0)
    ax.axhspan(lo, 0, color=HDR_ROSE, alpha=0.55, zorder=0, lw=0)
    zero_line(ax)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))


def fig_severity_gallery():
    """Severity sweep with a row of example inputs: per family, (top) the corrupted T1c input of one shared
    CodeBrain case (illustration only), (bottom) the population severity curves."""
    import numpy as np
    gdir = FIGDATA / "codebrain_gallery"
    if not (gdir / "gallery.npz").exists():
        print("gallery data not present yet; skipping fig_severity_gallery")
        return
    g = np.load(gdir / "gallery.npz")
    B = load("mria/summary_sweep.json")["cells"]
    A = load("mria/lattice_summary.json")["analyses"]["D_severity_curves"]["curves"]
    ys, xs = crop_box(g["brain_mask"], pad=6)
    ref = g["input_bias"][ys, xs]
    W, H = TEXT_W, 3.62
    fig = plt.figure(figsize=(W, H))
    left, right, colgap = 0.36, 0.04, 0.12
    cw = (W - left - right - 4 * colgap) / 5
    tile = cw * 0.86
    leg_h, title_h = 0.26, 0.21
    r1 = H - leg_h - title_h - tile
    cb = 0.36
    ch = r1 - 0.30 - cb
    curve_axes = []
    for k, (fam, name) in enumerate(SEV_FAMS):
        x0 = left + k * (cw + colgap)
        a = fig.add_axes([(x0 + (cw - tile) / 2) / W, r1 / H, tile / W, tile / H])
        inp = g[f"input_{fam}"][ys, xs]
        vmax = float(np.percentile(ref if fam == "noise" else inp, 99.5))
        a.imshow(inp, cmap="gray", vmin=0, vmax=max(vmax, 1e-6), interpolation="lanczos")
        a.set_xticks([]), a.set_yticks([]), a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(f"$\\bf{{({'abcde'[k]})}}$ {name}", fontsize=8, color=INK, pad=4)
        c = fig.add_axes([(x0 + 0.22) / W, cb / H, (cw - 0.22) / W, ch / H])
        _sev_panel(c, fam, B, A)
        c.set_xlabel("severity", labelpad=1)
        c.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: "0" if abs(v) < 1e-12 else f"{v:.2f}".replace("0.", ".").replace("-", "−")))
        c.tick_params(axis="y", pad=1.5)
        curve_axes.append(c)
    _sev_annotate(curve_axes)
    curve_axes[0].set_ylabel(r"$\Delta$SSIM (delete $-$ keep)", labelpad=2)
    fig.text(0.13 / W, (r1 + tile / 2) / H, "corrupted T1c input", rotation=90, ha="center", va="center",
             fontsize=8, color=INK)
    fig.legend(handles=_sev_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.4,
               columnspacing=2.0, fontsize=8)
    save_figure(fig, "fig_severity_gallery", ["mria/summary_sweep.json", "mria/lattice_summary.json",
                                             "figdata/codebrain_gallery/gallery.npz",
                                             "figdata/codebrain_gallery/gallery.json"],
                {"MRI_B_position": 0, "unit": "patient; 95% bootstrap intervals",
                 "families": [f for f, _ in SEV_FAMS]})


# ----------------------------------------------------------------------------------- detection vs value vs policy
def fig_detect_policy():
    # This file pools seeds; do not mix it with the older seed-macro
    # AUROCs outside runtime/data/new (notably noise relational AUROC differs).
    det = load("mria/predict_results.json")["anomaly_detection"]
    util = load("mria/masked_results.json")["results"]["per_family_deletion"]
    pred = load("mria/policy_full_results.json")
    pol = pred["policies"]["overall"]
    fams = [("subject_swap", "Swap"), ("misregistration", "Misreg."), ("regional_dropout", "Dropout"),
            ("motion", "Motion"), ("noise", "Noise"), ("bias", "Bias")]
    W, H = TEXT_W, 2.90
    fig = plt.figure(figsize=(W, H))
    a1 = fig.add_axes([0.69 / W, 0.44 / H, 1.24 / W, 1.92 / H])
    a2 = fig.add_axes([4.62 / W, 0.44 / H, 2.22 / W, 1.92 / H])
    positions = np.arange(len(fams))[::-1]
    for y, (k, name) in zip(positions, fams):
        d, u = det[k], util[k]["ssim_brain_sharedmask"]
        a1.plot([d["u_auc"], d["c_auc"]], [y, y], color=GREY, lw=1.0, zorder=2)
        a1.plot(d["u_auc"], y, "o", ms=4.5, mfc="white", mec=INK, mew=1.0, zorder=3)
        a1.plot(d["c_auc"], y, "o", ms=4.5, color=INK, zorder=3)
        # Outward offsets for nearly coincident points; labels never spill into the next row.
        close_pair = abs(d["u_auc"] - d["c_auc"]) < 0.09
        for field in ("u_auc", "c_auc"):
            offset, align = 0, "center"
            if close_pair:
                lower = d[field] == min(d["u_auc"], d["c_auc"])
                offset, align = (-4, "right") if lower else (4, "left")
            label = f"{d[field]:.2f}".removeprefix("0")
            a1.annotate(label, (d[field], y), xytext=(offset, 5), textcoords="offset points",
                        ha=align, va="bottom", fontsize=7.5)
        color = BLUE if u["ci95"][0] > 0 else ROSE if u["ci95"][1] < 0 else INK
        a1.text(1.52, y + 0.10, signed(u["estimate"]), transform=a1.get_yaxis_transform(),
                ha="center", va="center", fontsize=8, color=color)
        a1.text(1.52, y - 0.25, f"[{signed(u['ci95'][0])}, {signed(u['ci95'][1])}]",
                transform=a1.get_yaxis_transform(), ha="center", va="center", fontsize=7.5, color=color)
    a1.axvline(0.5, color=GREY, lw=0.7, ls=(0, (2, 2)))
    a1.set_xlim(0.39, 1.07)
    a1.set_xticks([0.5, 0.75, 1.0], [".50", ".75", "1.00"])
    a1.set_yticks(positions, [label for _, label in fams])
    a1.set_xlabel("Detection AUROC", labelpad=2)
    a1.text(1.52, 1.0, "ΔSSIM [95% CI]", transform=a1.transAxes,
            ha="center", va="bottom", fontsize=8)

    # (b) One labelled row per policy, two separate estimates on the same percent scale.
    names = [("single-oracle", "Oracle"), ("label-drop", "Perfect detector"),
             ("benefit-both", "Learned (u+c)"), ("argmax-c", "Max relational"),
             ("argmax-u", "Max unary"), ("keep", "Keep all")]
    for y, (key, lab) in zip(positions, names):
        p = pol[key]
        for field, offset, color, marker in [("recovered", 0.18, BLUE, "o"), ("harmful_rate", -0.18, ROSE, "s")]:
            value = 100 * p[field]
            lo, hi = np.array(p[field + "_ci"]) * 100
            a2.errorbar(value, y + offset, xerr=[[value - lo], [hi - value]], fmt=marker,
                        color=color, ms=4, capsize=2, elinewidth=1.0, zorder=3)
            a2.annotate(f"{value:.1f}".replace("-", "−"), (hi, y + offset), xytext=(4, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=8, color=color)
    zero_line(a2, vertical=True)
    a2.set_xlim(-40, 137)
    a2.set_xticks([0, 50, 100])
    a2.set_yticks(positions, [label for _, label in names])
    a2.set_xlabel("Share (%)", labelpad=2)
    for ax in (a1, a2):
        ax.set_ylim(-0.65, len(fams) - 0.35)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    fig.text(1.57 / W, 2.54 / H, r"$\bf{(a)}$ Detectability and value", ha="center", va="center", fontsize=8)
    fig.text(5.12 / W, 2.54 / H, r"$\bf{(b)}$ Deletion policies", ha="center", va="center", fontsize=8)
    fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=INK, label="Unary AUROC"),
                        Line2D([], [], ls="none", marker="o", ms=4.5, color=INK, label="Relational AUROC"),
                        Line2D([], [], color=BLUE, marker="o", ms=4, label="Oracle gain recovered"),
                        Line2D([], [], color=ROSE, marker="s", ms=4, label="Harmful actions")],
               loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, handlelength=1.1,
               columnspacing=1.2, handletextpad=0.4)
    save_figure(fig, "fig_detect_policy", ["mria/predict_results.json", "mria/masked_results.json",
                                          "mria/policy_full_results.json"],
                {"detection": {k: det[k] for k, _ in fams}, "detection_aggregation": "seed-pooled AUROC",
                 "deletion_utility": {k: util[k]["ssim_brain_sharedmask"] for k, _ in fams},
                 "policies": {k: pol[k] for k, _ in names}, "harmful_definition": pred["metadata"]["harmful_definition"]})


# ----------------------------------------------------------------------------------- SAR: cloud fraction
def fig_sar_curve():
    names = ["sar/unet/sar_results.json", "sar/transformer/sar_results.json"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.02))
    fig.subplots_adjust(left=.19, right=.97, bottom=.23, top=.75)
    statistics={}
    for name,style,model in zip(names,["-","--"],["SAR U-Net","SAR transformer"]):
        curve=load(name)["E2_E5_curve_by_cloud_frac"]
        statistics[model]=curve
        for key,col,mk,role in [("opt_del_ssim",BLUE,"o","optical"),("sar_del_ssim",ROSE,"^","SAR")]:
            x=np.array([sum(v["bin"])/2 for v in curve])
            means=np.array([v[key]["mean"] for v in curve])
            lo,hi=np.array([v[key]["ci"] for v in curve]).T
            ax.errorbar(x,means,yerr=[means-lo,hi-means],color=col,ls=style,
                        marker=mk,ms=3,mfc=col if model=="SAR U-Net" else "white",
                        capsize=1.4,elinewidth=.75,lw=1.1,label=f"{model}: {role}")
    zero_line(ax)
    ax.set_xlim(0,1); ax.set_ylim(-.09,.02)
    ax.set_xticks([0,.25,.5,.75,1],["0",".25",".5",".75","1"])
    ax.set_yticks([-.08,-.04,0],["−.08","−.04","0"])
    ax.set_xlabel("Input cloud fraction",labelpad=2)
    ax.set_ylabel(r"$\Delta$SSIM",labelpad=2)
    ax.grid(axis="x",visible=False)
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",ncol=2,
               bbox_to_anchor=(.52,1.01),handlelength=1.6,columnspacing=.9,handletextpad=.4)
    save_figure(fig,"fig_sar_curve",names,statistics)

def fig_sar():
    """Full-width SAR--optical figure: (a) median examples per cloud stratum, (b) deletion utility curve."""
    import numpy as np
    R = load("sar_results.json")
    qpath = ROOT / "data/figdata/sar_qual.npz"
    if not R or not qpath.exists():
        print("SAR qualitative arrays not present; skipping fig_sar")
        return
    q = np.load(qpath)
    meta = {m["stratum"]: m for m in load("sar_qual.json")}
    strata = [s for s in ("clear", "partial", "overcast") if s in meta]
    tile, gap, rgap = 0.70, 0.07, 0.25
    top, bottom = 0.50, 0.25
    nrow = len(strata)
    H = top + bottom + nrow * tile + (nrow - 1) * rgap
    fig = plt.figure(figsize=(TEXT_W, H))
    x0 = 0.34
    cols = ("SAR (VV)", "Cloudy\noptical", "Clear\ntarget", "Keep all", "Remove\noptical")

    def rgb(a, hi):
        return np.clip(np.transpose(a, (1, 2, 0)) / hi, 0, 1) ** (1 / 1.4)

    for r, s in enumerate(strata):
        m = meta[s]
        y = H - top - (r + 1) * tile - r * rgap
        hi = float(np.percentile(q[f"{s}_target_rgb"], 99))
        hc = float(np.percentile(q[f"{s}_cloudy_rgb"], 99.5))  # cloudy input: own stretch, else overcast saturates
        imgs = [q[f"{s}_sar"][0], rgb(q[f"{s}_cloudy_rgb"], max(hc, hi)), rgb(q[f"{s}_target_rgb"], hi),
                rgb(q[f"{s}_keep_rgb"], hi), rgb(q[f"{s}_sar_rgb"], hi)]
        for c, im in enumerate(imgs):
            ax = fig.add_axes([(x0 + c * (tile + gap)) / TEXT_W, y / H, tile / TEXT_W, tile / H])
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1, interpolation="lanczos")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            frame = {1: ROSE, 4: BLUE}.get(c)
            for sp in ax.spines.values():
                sp.set_visible(frame is not None)
                if frame:
                    sp.set_color(frame), sp.set_linewidth(1.6)
            if r == 0:
                ax.set_title(cols[c], fontsize=8, color=INK, pad=3)
            if c in (3, 4):
                v = m["recomputed"]["keep" if c == 3 else "sar"]["ssim"]
                ax.text(0.5, -0.03, f"SSIM {v:.3f}", transform=ax.transAxes, ha="center", va="top",
                        fontsize=8, color=INK)
        lab = {"clear": "clear", "partial": "partial", "overcast": "overcast"}[s]
        fig.text((x0 - 0.06) / TEXT_W, (y + tile / 2) / H, f"{lab}\ncloud {m['cloud_frac']:.2f}", rotation=90,
                 ha="right", va="center", fontsize=8, color=INK)
    fig.text((x0 + (5 * tile + 4 * gap) / 2) / TEXT_W, (H - 0.05) / H,
             r"$\bf{(a)}$ Median-effect examples", ha="center", fontsize=8, color=INK, va="top")

    # (b) deletion utility by cloud fraction
    C = R["E2_E5_curve_by_cloud_frac"]
    bx0 = x0 + 5 * (tile + gap) + 0.72
    ax = fig.add_axes([bx0 / TEXT_W, 0.48 / H, (TEXT_W - bx0 - 0.08) / TEXT_W, (H - 0.98) / H])
    for key, col, mk, lab in (("opt_del_ssim", BLUE, "o", "delete cloudy optical"),
                              ("sar_del_ssim", ROSE, "^", "delete SAR")):
        pts = [((b["bin"][0] + b["bin"][1]) / 2, b[key]) for b in C if b.get(key)]
        xs = [p[0] for p in pts]
        ms = [p[1]["mean"] for p in pts]
        ax.errorbar(xs, ms, yerr=[[a - p[1]["ci"][0] for a, p in zip(ms, pts)],
                                  [p[1]["ci"][1] - a for a, p in zip(ms, pts)]],
                    color=col, lw=1.5, marker=mk, ms=3.8, capsize=1.5, elinewidth=0.8, label=lab)
    zero_line(ax)
    lo, hi_ = ax.get_ylim()
    ax.axhspan(0, max(hi_, 0.01), color=HDR_BLUE, alpha=0.55, lw=0, zorder=0)
    ax.axhspan(min(lo, -0.01), 0, color=HDR_ROSE, alpha=0.55, lw=0, zorder=0)
    ax.set_ylim(lo, hi_)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".5", ".75", "1"])
    ax.set_xlabel("input cloud fraction")
    ax.set_ylabel(r"$\Delta$SSIM (delete $-$ keep)")
    ax.legend(loc="lower right", handlelength=1.6, fontsize=8)
    fig.text((bx0 + (TEXT_W - bx0 - 0.08) / 2) / TEXT_W, (H - 0.05) / H,
             r"$\bf{(b)}$ Deletion utility", ha="center", fontsize=8, color=INK, va="top")
    save_figure(fig, "fig_sar", ["sar_results.json", "sar_qual.npz", "sar_qual.json"],
                {"strata": strata, "unit": "ROI; 95% bootstrap intervals"})


# ------------------------------------------------------------------------- D1 dense quantitative rows
def dense_severity_panel(ax, family):
    """Same recorded curves, 3-panel print geometry; no resampling or new data."""
    B = load("codebrain/endpoints.json")["cells"]
    A = load("mria/endpoints.json")["severity"]
    cells = sorted((c for c in B.values() if c["family"] == family and c["corruption_position"] == 0),
                   key=lambda c: c["corruption_severity"])
    x = [c["corruption_severity"] for c in cells]
    series = []
    for metric, color, marker, linestyle in [("masked_ssim", BLUE, "o", "-"),
                                            ("ssim", GREY, "D", (0, (3, 2)))]:
        values = [c["metrics"][metric] for c in cells]
        series.append((x, [v["mean"] for v in values],
                       [v["patient_bootstrap_95_ci"] for v in values], color, marker, linestyle))
    if family in A:
        points = sorted((float(s), v["ssim_brain"]) for s, v in A[family].items() if v and v.get("ssim_brain"))
        series.append(([s for s, _ in points], [v["mean"] for _, v in points],
                       [v["ci95"] for _, v in points], ROSE, "^", "-"))
    for xs, means, intervals, color, marker, linestyle in series:
        lo, hi = np.array(intervals).T
        ax.errorbar(xs, means, yerr=[np.array(means) - lo, hi - means],
                    color=color, marker=marker, ms=3, lw=1.2, ls=linestyle,
                    mfc="white" if color == GREY else color, capsize=1.5, elinewidth=.75)
    zero_line(ax)
    ax.set_xlim(.16, 1.08)
    measured_severities = sorted({s for xs, *_ in series for s in xs})
    ax.set_xticks(measured_severities,
                  [f"{s:g}".removeprefix("0") for s in measured_severities])
    ax.set_xlabel("Severity", labelpad=2)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-10
                                              else f"{v:.2f}".replace("0.", ".").replace("-", "−")))
    ax.tick_params(pad=2)
    return {"MRI_B": cells, "MRI_A": A.get(family)}


def dense_severity_handles():
    return [Line2D([], [], color=BLUE, marker="o", ms=3, lw=1.2, label="CodeBrain brain"),
            Line2D([], [], color=ROSE, marker="^", ms=3, lw=1.2, label="MRI-A brain"),
            Line2D([], [], color=GREY, marker="D", ms=3, mfc="white", lw=1.2,
                   ls=(0, (3, 2)), label="CodeBrain image")]


def dense_row_axes(height=2.12):
    fig = plt.figure(figsize=(TEXT_W, height))
    # Three equal 2.29-inch panel cells with local room for labels.
    axes = [fig.add_axes([x / TEXT_W, .36 / height, w / TEXT_W, 1.34 / height])
            for x, w in [(.56, 1.61), (2.84, 1.61), (5.12, 1.66)]]
    return fig, axes


def fig_intervention_row():
    fig, axes = dense_row_axes()
    removal = load("mria/endpoints.json")["removal_vs_zero_fill"]
    labels = ["Swap", "Misreg.", "Dropout", "Motion", "Noise", "Bias"]
    rows = [(label, {"U":removal[family]["removal"],"Z":removal[family]["zero_fill"]})
            for (family, _), label in zip(MRI_FAMILIES, labels)]
    ax = axes[0]
    for y, (_, pair) in zip(range(len(rows) - 1, -1, -1), rows):
        ax.plot([pair["U"]["mean"], pair["Z"]["mean"]], [y, y], color="#BBBBBB", lw=.7)
        for key, color, marker in [("U", BLUE, "o"), ("Z", ROSE, "s")]:
            v = pair[key]
            mean, (lo, hi) = v["mean"], v["ci95"]
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt=marker,
                        color=color, ms=3, capsize=1.4, elinewidth=.8)
            # Values are tabulated; the axis avoids collisions in this dense panel.
    ax.set_yticks(range(len(rows)), [label for label, _ in rows][::-1])
    ax.set_ylim(-.50, len(rows) - .15)
    ax.set_xlim(-.30, .115)
    ax.set_xticks([-.2, 0, .1], ["−.2", "0", ".1"])
    ax.set_xlabel(r"$\Delta$SSIM", labelpad=2)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    zero_line(ax, vertical=True)
    motion = dense_severity_panel(axes[1], "motion")
    noise = dense_severity_panel(axes[2], "noise")
    for ax in axes[1:]:
        ax.set_ylabel(r"$\Delta$SSIM", labelpad=1)
    for ax, letter, name in zip(axes, "abc", ["Removal vs. zero-fill", "Motion", "Noise: scoring support"]):
        panel_label(ax, letter, name)
    strongest_noise = noise["MRI_B"][-1]["metrics"]
    axes[2].text(.08, .87, signed(strongest_noise["ssim"]["mean"]) + " image",
                 color=GREY, transform=axes[2].transAxes, fontsize=7.5)
    axes[2].text(.08, .35, signed(strongest_noise["masked_ssim"]["mean"]) + " brain",
                 color=BLUE, transform=axes[2].transAxes, fontsize=7.5)
    handles = [Line2D([], [], color=BLUE, marker="o", ms=3, lw=1, label="Removal"),
               Line2D([], [], color=ROSE, marker="s", ms=3, lw=1, label="Zero-fill")]
    fig.legend(handles=handles + dense_severity_handles(), loc="upper center", ncol=5,
               bbox_to_anchor=(.5, 1.02), columnspacing=.8, handlelength=1.2, handletextpad=.35)
    # Ensure all labels remain legible at the unchanged 6.875-inch print width.
    from matplotlib.text import Text
    for artist in fig.findobj(Text):
        artist.set_fontsize(max(8, artist.get_fontsize()))
    save_figure(fig, "fig_intervention_row",
                ["mria/endpoints.json", "codebrain/endpoints.json"],
                {"removal": rows, "motion": motion, "noise": noise, "patients":224})


def fig_severity_row():
    fig,axes=dense_row_axes(height=2.30)
    statistics={}
    for ax,letter,family,name in zip(axes[:2],"ab",["ghost","resolution"],["BraTS: ghosting","BraTS: resolution"]):
        statistics[family]=dense_severity_panel(ax,family)
        ax.set_ylabel(r"$\Delta$SSIM",labelpad=1)
        panel_label(ax,letter,name)
    # The first 32 records are the all-subject family/severity estimands cited
    # by I#/0 through I#/31; later records stratify by site and contrast.
    records=load("ixi/interventions.json")[:32]
    ax=axes[2]
    for family,color,marker in [("noise",BLUE,"o"),("ghosting",ROSE,"s")]:
        points=sorted([p for p in records if p["family"]==family],key=lambda v:v["severity"])
        x=[v["severity"] for v in points]
        for metric,linestyle in [("ssim_brain","-"),("ssim_whole","--")]:
            v=[p["remove"][metric] for p in points]
            m=np.array([q["mean"] for q in v]);lo,hi=np.array([q["ci95"] for q in v]).T
            ax.errorbar(x,m,yerr=[m-lo,hi-m],color=color,marker=marker,ms=3,lw=1.1,
                        ls=linestyle,mfc=color if metric=="ssim_brain" else "white",capsize=1.3,elinewidth=.7)
        statistics[family+"_ixi"]=points
    zero_line(ax)
    ax.set_xticks([.25,.5,.75,1],[".25",".5",".75","1"])
    ax.set_xlim(.16,1.08); ax.set_ylim(-.15,.55)
    ax.set_yticks([0,.25,.5],["0",".25",".5"])
    ax.set_xlabel("Severity",labelpad=2);ax.set_ylabel(r"$\Delta$SSIM",labelpad=1)
    ax.grid(axis="x",visible=False)
    panel_label(ax,"c","IXI: noise and ghosting")
    noise_high=next(p for p in records if p["family"]=="noise" and p["severity"]==1)
    noise_brain=noise_high["remove"]["ssim_brain"]["mean"]
    ax.annotate("brain "+signed(noise_brain),(1,noise_brain),xytext=(-3,-7),textcoords="offset points",
                ha="right",va="top",color=BLUE,fontsize=7.5)
    handles=dense_severity_handles()[:1]+[dense_severity_handles()[2]]
    for color,marker,label in [(BLUE,"o","IXI noise (c)"),(ROSE,"s","IXI ghost (c)")]:
        handles.append(Line2D([],[],color=color,marker=marker,ms=3,lw=1.1,label=label))
    fig.legend(handles=handles,loc="upper center",ncol=4,bbox_to_anchor=(.5,1.01),
               columnspacing=1.2,handlelength=1.5,handletextpad=.4)
    fig.text(.50,.85,"IXI: solid = brain, dashed = whole image",ha="center",fontsize=7.5,color=INK)
    save_figure(fig,"fig_severity_row",["mria/endpoints.json",
                "codebrain/endpoints.json","ixi/interventions.json"],statistics)

def fig_detect_row():
    det=load("mria/detection_seed_macro.json")["groups"]["new224"]
    util=load("mria/endpoints.json")["table1"]
    ixi=load("ixi/detection.json")
    fig,axes=dense_row_axes(height=2.25)
    fams=[(f,l) for (f,_),l in zip(MRI_FAMILIES,["Swap","Misreg.","Dropout","Motion","Noise","Bias"])]
    ypos=np.arange(6)[::-1]
    for y,(family,_) in zip(ypos,fams):
        for field,col,mk in [("unary",BLUE,"o"),("relational",ROSE,"s")]:
            v=det[family][field];m=v["auc"];lo,hi=v["ci95"]
            axes[0].errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt=mk,color=col,ms=3,capsize=1,elinewidth=.65)
        v=util[family]["ssim_brain"];m=v["mean"];lo,hi=v["ci95"]
        col=BLUE if lo>0 else ROSE if hi<0 else GREY
        axes[1].errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt="o",color=col,ms=3,capsize=1.5,elinewidth=.8)
        axes[1].text(1.02,y,signed(m),transform=axes[1].get_yaxis_transform(),fontsize=7.5,color=col,va="center")
    axes[1].set_position([2.83/TEXT_W,.36/2.25,1.25/TEXT_W,1.34/2.25])
    ifams=[("swap","Swap"),("misregistration","Misreg."),("dropout","Dropout"),("motion","Motion"),("ghosting","Ghost")]
    for y,(family,_) in zip(np.arange(5)[::-1],ifams):
        d=next(v for v in ixi if v["family"]==family and v["severity"]==1)
        for task,col,mk in [("case_detection",BLUE,"o"),("source_attribution",ROSE,"s")]:
            v=d[task]["relational"];m=v["auroc"];lo,hi=v["ci95"]
            axes[2].errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt=mk,color=col,ms=3,capsize=1,elinewidth=.65)
    for i,ax in enumerate(axes):
        names=fams if i<2 else ifams
        ax.set_yticks(np.arange(len(names))[::-1],[n for _,n in names])
        ax.set_ylim(-.65,len(names)-.35)
        ax.tick_params(axis="y",length=0,pad=3);ax.grid(axis="y",visible=False)
        ax.spines["left"].set_visible(False)
    for ax in (axes[0],axes[2]):
        ax.set_xlim(.38,1.04);ax.set_xticks([.5,.75,1],[".5",".75","1"])
        ax.axvline(.5,color=GREY,lw=.7,ls=(0,(2,2)))
        ax.set_xlabel("AUROC",labelpad=2)
    axes[1].set_xlim(-.032,.087)
    axes[1].set_xticks([0,.04,.08],["0",".04",".08"])
    axes[1].set_xlabel(r"Brain $\Delta$SSIM",labelpad=2);zero_line(axes[1],vertical=True)
    for ax,letter,name in zip(axes,"abc",["MRI-A: detection","MRI-A: source value","IXI: two-source evidence"]):
        panel_label(ax,letter,name)
    fig.legend(handles=[
        Line2D([],[],color=BLUE,marker="o",ms=3,lw=1,label="Unary (a) / case detection (c)"),
        Line2D([],[],color=ROSE,marker="s",ms=3,lw=1,label="Relational (a) / source attribution (c)")],
        loc="upper center",ncol=2,bbox_to_anchor=(.5,1.01),columnspacing=1.5,handlelength=1.5)
    save_figure(fig,"fig_detect_row",["mria/detection_seed_macro.json",
                "mria/endpoints.json","ixi/detection.json"],
                {"detection":det,"utility":util,"ixi_detection":ixi,
                 "aggregation":"MRI-A matched within-generator macro AUROC; patient-bootstrap intervals"})

def fig_removability():
    """H versus V with a BraTS detail panel and directly labelled families."""
    sources=["policy/mria_decomposition_stratified.json",
             "review_checks/e4_codebrain_position0.json", "lso_decomposition/ixi_decomposition.json"]
    data={m:load(s)["groups"] for m,s in zip(("mria","codebrain","ixi"),sources)}
    cb=load(sources[1])
    height=2.62
    fig=plt.figure(figsize=(TEXT_W,height))
    axes=[fig.add_axes([.49/TEXT_W,.39/height,2.80/TEXT_W,1.82/height]),
          fig.add_axes([3.94/TEXT_W,.39/height,2.82/TEXT_W,1.82/height])]
    style={"mria":(BLUE,"o","MRI-A"),"codebrain":(ROSE,"s","CodeBrain, position 0"),"ixi":(GREY,"^","IXI")}
    names={"subject_swap":"Swap","swap":"Swap","misregistration":"Misreg.",
           "regional_dropout":"Dropout","dropout":"Dropout","motion":"Motion","noise":"Noise",
           "bias":"Bias","ghost":"Ghost","ghosting":"Ghost","resolution":"Resolution"}
    stats={}
    for m,groups in data.items():
        stats[m]={}
        color,marker,_=style[m]
        for fam,g in groups.items():
            if fam=="overall" or "_position" in fam:continue
            h,v=g["metrics"]["ssim_brain"]["H"],g["metrics"]["ssim_brain"]["V"]
            stats[m][fam]={"H":h,"V":v}
            for ax in ([axes[0],axes[1]] if m!="ixi" else [axes[0]]):
                ax.errorbar(h["mean"],v["mean"],xerr=[[h["mean"]-h["ci95"][0]],[h["ci95"][1]-h["mean"]]],
                    yerr=[[v["mean"]-v["ci95"][0]],[v["ci95"][1]-v["mean"]]],fmt=marker,color=color,
                    ms=3.5,capsize=1.7,elinewidth=.8,zorder=4)
    offsets={
        "ixi":{"bias":(.035,.185),"ghosting":(.075,.155),"swap":(.145,.080),
               "motion":(.180,.190),"dropout":(.245,.158),"resolution":(.285,.080),
               "misregistration":(.340,.173),"noise":(.418,.083)},
        "mria":{"bias":(.007,.009),"noise":(.027,.014),"motion":(.037,.049),
                "regional_dropout":(.058,.009),"misregistration":(.084,.050),"subject_swap":(.103,.010)},
        "codebrain":{"bias":(.009,.066),"noise":(.025,.083),"motion":(.044,.067),
                     "ghost":(.066,.085),"resolution":(.087,.067)}}
    for m,locs in offsets.items():
        ax=axes[0] if m=="ixi" else axes[1]
        for fam,xytext in locs.items():
            d=stats[m][fam]
            ax.annotate(names[fam],(d['H']['mean'],d['V']['mean']),xytext=xytext,
                textcoords='data',fontsize=7.5,color=style[m][0],ha='center',va='center',
                bbox=dict(boxstyle='square,pad=.05',fc='white',ec='none',alpha=.9),
                arrowprops=dict(arrowstyle='-',color=style[m][0],lw=.55,shrinkA=1,shrinkB=3),zorder=5)
    for ax,limit in zip(axes,[.46,.112]):
        ax.plot([0,limit],[0,limit],color=INK,lw=.75,ls=(0,(3,2)),zorder=1)
        ax.set_xlim(0,limit)
        ax.set_xlabel(r'Corruption harm $H$',labelpad=2)
        ax.set_ylabel(r'Clean information value $V$',labelpad=2)
        ax.tick_params(pad=2)
    axes[0].set_ylim(0,.245);axes[0].set_xticks([0,.1,.2,.3,.4]);axes[0].set_yticks([0,.1,.2])
    axes[1].set_ylim(0,.094);axes[1].set_xticks([0,.025,.05,.075,.1]);axes[1].set_yticks([0,.025,.05,.075])
    axes[0].text(.020,.227,'Information dominates',fontsize=7.5,color=ROSE)
    axes[0].text(.270,.025,'Harm dominates',fontsize=7.5,color=BLUE)
    axes[0].text(.202,.212,r'$H=V$',fontsize=7.5,rotation=40,color=INK)
    from matplotlib.patches import Rectangle
    axes[0].add_patch(Rectangle((0,0),.112,.046,fill=False,edgecolor=INK,lw=.7,ls=':'))
    axes[0].annotate('BraTS detail →',(.084,.044),xytext=(.04,.064),fontsize=7.5,
                     arrowprops=dict(arrowstyle='-',lw=.5,color=INK),color=INK)
    for ax,letter,title in zip(axes,'ab',['All testbeds','BraTS detail']):panel_label(ax,letter,title)
    fig.legend(handles=[Line2D([],[],color=c,marker=mk,ms=4,lw=0,label=label) for c,mk,label in style.values()],
               loc='upper center',bbox_to_anchor=(.5,1.01),ncol=3,columnspacing=2,handletextpad=.5)
    save_figure(fig,'fig_removability',sources,{'groups':stats,'position0_derivation':cb,'unit':'patient; 95% marginal intervals'})


def fig_cross_action():
    """Recognition -> benefit ranking -> executable action, one row per testbed (absent = no marker)."""
    cross=load("cross_testbed/cross_testbed.json")
    rows={r["id"]:r for r in cross["rows"]}
    rows['sen12mscrts']=load('sen12mscrts/cross_testbed_row.json')
    sources=['cross_testbed/cross_testbed.json','sen12mscrts/cross_testbed_row.json']
    for model,rid in [('mria','mria_lso'),('codebrain','cb_lso')]:
        source=f'lso_decomposition/{model}_lso_evaluation.json';sources.append(source)
        g=load(source)['groups']['overall']
        policy_source=f'policy/{model}_nested_policies.json';sources.append(policy_source)
        p=load(policy_source)['groups']['overall']['policies']
        rows[rid]={'id':rid,'metrics':{'lso_benefit':dict(mean=g['benefit_auc']['LSO']['auc'],ci95=g['benefit_auc']['LSO']['ci95']),
            'label_gain':p['label_informed']['gain'],'label_harm':p['label_informed']['overall_harm'],
            'lso_gain':p['LSO']['gain'],'lso_harm':p['LSO']['overall_harm'],'oracle':p['single_deletion_oracle']['gain']}}
    order=[("mria","MRI-A"),("mria_lso","MRI-A, LSO"),("cb_all","CodeBrain, all $K$"),("cb_2","CodeBrain, $K{=}2$"),
           ("cb_3","CodeBrain, $K{=}3$"),("ixi_synthetic","IXI, synthetic"),("ixi_natural","IXI, natural"),
           ("cb_lso","CodeBrain, LSO"),("unet","SAR U-Net"),("transformer","SAR transformer"),('sen12mscrts','SEN12MS-CR-TS')]
    # Place the matched CodeBrain LSO cohort alongside its original cohorts.
    order.insert(5,order.pop(7))
    height=2.92
    fig=plt.figure(figsize=(TEXT_W,height))
    axes=[fig.add_axes([x/TEXT_W,.36/height,w/TEXT_W,1.95/height])
          for x,w in [(1.12,1.62),(3.07,1.86),(5.25,1.5)]]
    ypos=np.arange(len(order))[::-1]
    off=.17

    def point(ax,metric,y,col,mk,scale=1.0):
        if metric is None: return
        m=metric["mean"]*scale;ci=metric.get("ci95") or []
        xerr=[[m-ci[0]*scale],[ci[1]*scale-m]] if len(ci)==2 else None
        ax.errorbar(m,y,xerr=xerr,fmt=mk,color=col,ms=3.2,capsize=1,elinewidth=.65,zorder=3)

    for y,(rid,_) in zip(ypos,order):
        M=rows[rid]["metrics"]
        point(axes[0],M.get("detection"),y+off,BLUE,"o")
        point(axes[0],M.get("benefit"),y-off,ROSE,"s")
        point(axes[0],M.get("lso_benefit"),y,INK,"^")
        point(axes[1],M.get("label_gain"),y+off,BLUE,"o")
        point(axes[1],M.get("learned_gain"),y,ROSE,"s")
        point(axes[1],M.get("oracle"),y-off,GREY,"D")
        point(axes[1],M.get("lso_gain"),y,INK,"^")
        point(axes[2],M.get("label_harm"),y+off,BLUE,"o",100)
        point(axes[2],M.get("learned_harm"),y-off,ROSE,"s",100)
        point(axes[2],M.get("lso_harm"),y-off,INK,"^",100)
    for i,ax in enumerate(axes):
        ax.set_yticks(ypos,[n for _,n in order] if i==0 else [])
        ax.set_ylim(-.6,len(order)-.4)
        ax.tick_params(axis="y",length=0,pad=3);ax.grid(axis="y",visible=False)
        ax.spines["left"].set_visible(False)
        for b in (len(order)-2.5,len(order)-6.5,len(order)-8.5):
            ax.axhline(b,color="#D0D0D0",lw=.5,zorder=0)
    axes[0].set_xlim(.45,1.03);axes[0].set_xticks([.5,.75,1],[".5",".75","1"])
    axes[0].axvline(.5,color=GREY,lw=.7,ls=(0,(2,2)));axes[0].set_xlabel("AUROC",labelpad=2)
    axes[1].set_xlim(-.045,.13);axes[1].set_xticks([-.04,0,.04,.08,.12],["−.04","0",".04",".08",".12"])
    zero_line(axes[1],vertical=True);axes[1].set_xlabel(r"$\Delta$SSIM over keep-all",labelpad=2)
    axes[2].set_xlim(-2,62);axes[2].set_xticks([0,20,40,60]);axes[2].set_xlabel("Harmed cases (%)",labelpad=2)
    for ax,letter,name in zip(axes,"abc",["Recognition vs. benefit","Gain over keep-all","Harm"]):
        panel_label(ax,letter,name)
    fig.legend(handles=[
        Line2D([],[],color=BLUE,marker="o",ms=3.2,lw=1,label="Detection (a) / label-informed (b,c)"),
        Line2D([],[],color=ROSE,marker="s",ms=3.2,lw=1,label="Benefit (a) / learned policy (b,c)"),
        Line2D([],[],color=GREY,marker="D",ms=3.2,lw=0,label="Single-deletion oracle (b)"),
        Line2D([],[],color=INK,marker="^",ms=3.5,lw=0,label="Target-free LSO")],
        loc="upper center",ncol=2,bbox_to_anchor=(.5,1.01),columnspacing=1.8,handlelength=1.4)
    save_figure(fig,"fig_cross_action",sources,
                {"rows":list(rows.values()),"harm_definition":cross["harm_definition"]})


if __name__ == "__main__":
    import argparse
    figures = {f.__name__: f for f in (fig_intervention_row, fig_severity_row, fig_detect_row,
                                      fig_utility_sources, fig_sar_curve, fig_cross_action, fig_removability)}
    legacy = {f.__name__: f for f in (fig_teaser_full, fig_removal_scatter, fig_detect_policy,
                                     fig_severity_gallery, fig_sar)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices={**figures, **legacy})
    args = parser.parse_args()
    for name in ([args.figure] if args.figure else figures):
        {**figures, **legacy}[name]()
    print("figures written to", OUT)
