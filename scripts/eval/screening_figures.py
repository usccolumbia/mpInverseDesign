"""Figures of the screening results.

Reads per_seed.csv, fronts.json, library_filtered_annotated.csv and
candidates_<objective>.csv (screening_metrics.py, then screening_chemistry.py)
and writes, in --out-dir:

  sweep.{pdf,png}           recall and recall@N across the band-gap and
                            bulk-modulus target sweeps
  named_hits.{pdf,png}      true fronts in (E_g, K_VRH) for the four conventions,
                            with the structures MEX-Multi recovers labeled
  hull_chemistry.{pdf,png}  energy above hull and chemical family of the
                            selected structures, per variant and convention

Run from the repository root:
  python scripts/eval/screening_figures.py --results-dir results/screening
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screening_chemistry import family  # noqa: E402

ARMS = ["MEX-Single", "MEX-Multi", "ERM-Single", "ERM-Multi"]
# colour follows the variant
COL = {"MEX-Single": "#7b5cd6", "MEX-Multi": "#2a78d6", "ERM-Single": "#c2185b", "ERM-Multi": "#1b9e77"}
MRK = {"MEX-Single": "s", "MEX-Multi": "o", "ERM-Single": "^", "ERM-Multi": "D"}
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e4e2dc"
TRUE_FRONT = "#eb6834"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})



# ---------------------------------------------------------------- sweep
def sweep():
    gap = [0.5, 1.0, 1.4, 2.0, 3.0, 4.0]
    kk = [10, 30, 100, 300]
    specs = [("gap", [f"gap{t:g}_kmax" for t in gap], gap, "band-gap target $t$ (eV)",
              r"($\min\,E_\mathrm{form}$, $|E_g - t|$, $\max\,K_\mathrm{VRH}$)"),
             ("k", [f"gap1.4_k{k}" for k in kk], kk, r"bulk-modulus target $K$ (GPa)",
              r"($\min\,E_\mathrm{form}$, $|E_g - 1.4|$, $|\log_{10}K_\mathrm{VRH} - \log_{10}K|$)")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex="col")
    for c, (_, objs, xs, xlab, title) in enumerate(specs):
        for r, (metric, ylab) in enumerate([("recall", "recall (%)"), ("recall_at_N", "recall at matched $N$ (%)")]):
            ax = axes[r, c]
            for a in ARMS:
                m = np.array([df[(df.objective == o) & (df.arm == a)][metric].mean() for o in objs])
                s = np.array([df[(df.objective == o) & (df.arm == a)][metric].std(ddof=0) for o in objs])
                ax.fill_between(xs, m - s, m + s, color=COL[a], alpha=0.12, lw=0)
                ax.plot(xs, m, color=COL[a], lw=2, marker=MRK[a], ms=5.5, mec="white", mew=0.8, label=a)
            if c == 1:
                ax.set_xscale("log")
                ax.set_xticks(xs)
                ax.set_xticklabels([str(x) for x in xs])
                ax.minorticks_off()
            else:
                ax.set_xticks(xs)
            ax.set_ylim(0, 78)
            ax.set_ylabel(ylab)
            if r == 0:
                ax.set_title(title, color=INK, fontsize=8.5)
                tf = [int(df[df.objective == o].true_front.iloc[0]) for o in objs]
                for x, n in zip(xs, tf):
                    ax.annotate(f"{n}", (x, 74), ha="center", fontsize=7, color=INK2)
            else:
                ax.set_xlabel(xlab)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    for ax, lab in zip(axes.flat, "abcd"):
        ax.text(-0.13, 1.04, f"({lab})", transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "sweep.pdf")
    fig.savefig(OUT / "sweep.png", dpi=200)
    plt.close(fig)


def place_labels(ax, fig, lab):
    """Greedy, collision-free direct labels with thin leader lines."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    placed = []
    pts = ax.transData.transform(np.c_[lab.band_gap.values, lab.K_GPa.values])
    ring = [(dx * rad, dy * rad) for rad in (10, 18, 28, 40, 54, 70, 88, 108)
            for dx, dy in [(1, -1), (1, 1), (0.4, -1.3), (-1, -1), (-1, 1), (1.4, 0), (-1.4, 0), (1, -0.5), (0.5, 1.2)]]
    axbox = ax.get_window_extent(r)
    for (_, row), (px, py) in zip(lab.iterrows(), pts):
        name = {"TaNO": "TaON", "NbNO": "NbON"}.get(row.pretty_formula, row.pretty_formula)
        f = "".join(f"$_{{{ch}}}$" if ch.isdigit() else ch for ch in name)
        for dx, dy in ring:
            t = ax.annotate(f, (row.band_gap, row.K_GPa), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7, color=INK, ha="left" if dx >= 0 else "right",
                            va="bottom" if dy >= 0 else "top",
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0, shrinkB=2))
            bb = t.get_window_extent(r).expanded(1.08, 1.15)
            hit_pt = any(bb.contains(x, y) for x, y in pts)
            if (not any(bb.overlaps(o) for o in placed) and not hit_pt
                    and axbox.contains(bb.x0, bb.y0) and axbox.contains(bb.x1, bb.y1)):
                placed.append(bb)
                break
            t.remove()


# ---------------------------------------------------------------- named hits
WORD = {2: "two", 3: "three", 4: "four", 5: "five"}


def hits():
    panels = [("min_min_min", r"(a) reference: ($\min\,E_\mathrm{form}$, $\min\,E_g$, $\min\,K_\mathrm{VRH}$)"),
              ("min_1.4_max", r"(b) photovoltaic-like: ($\min\,E_\mathrm{form}$, $|E_g-1.4|$, $\max\,K_\mathrm{VRH}$)"),
              ("min_max_max", r"(c) stiff wide-gap: ($\min\,E_\mathrm{form}$, $\max\,E_g$, $\max\,K_\mathrm{VRH}$)"),
              ("min_min_max", r"(d) stiff conductor: ($\min\,E_\mathrm{form}$, $\min\,E_g$, $\max\,K_\mathrm{VRH}$)")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.8))
    axes = axes.ravel()
    for ax, (obj, title) in zip(axes, panels):
        cand = pd.read_csv(RES / f"candidates_{obj}.csv")
        ax.scatter(lib.band_gap, lib.k_vrh_gpa, s=3, c="#c9c7bf", lw=0, rasterized=True, label="library (4,773)")
        ax.scatter(cand.band_gap, cand.K_GPa, s=46, facecolors="none", edgecolors=TRUE_FRONT, lw=1.3,
                   label="true front")
        rec = cand[cand["MEX-Multi"] >= max(2, int(np.ceil(NS / 2)))]
        ax.scatter(rec.band_gap, rec.K_GPa, s=16, c=COL["MEX-Multi"], lw=0,
                   label=f"recovered by MEX-Multi in at least {WORD[max(2, int(np.ceil(NS / 2)))]} of {WORD[NS]} seeds")
        lab = rec.drop_duplicates("pretty_formula").sort_values(["MEX-Multi", "band_gap"], ascending=[False, True]).head(12)
        ax.set_yscale("log")
        if obj == "min_1.4_max":                       # zoom: the front sits at 1-3 eV, 100-500 GPa
            ax.set_ylim(20, 900)
            ax.set_xlim(-0.2, 5.2)
            ax.set_yticks([20, 50, 100, 200, 500])
            ax.set_yticklabels(["20", "50", "100", "200", "500"])
            ax.minorticks_off()
        elif obj == "min_min_min":                     # the reference front reaches down to ~1 GPa
            ax.set_ylim(0.8, 900)
            ax.set_xlim(-0.3, 10)
        else:
            ax.set_ylim(3, 900)
            ax.set_xlim(-0.3, 10)
        place_labels(ax, fig, lab)
        ax.set_xlabel("measured band gap $E_g$ (eV)")
        ax.set_ylabel(r"measured $K_\mathrm{VRH}$ (GPa)")
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        if obj == "min_1.4_max":
            ax.axvline(1.4, color=INK2, lw=0.8, ls=(0, (3, 2)))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=8, markerscale=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT / "named_hits.pdf")
    fig.savefig(OUT / "named_hits.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- hull + chemistry
FAMS = [("fluoride", ["fluoride", "oxyfluoride"]), ("other halide", ["other halide"]),
        ("oxide", ["oxide"]), ("nitride, oxynitride", ["nitride", "oxynitride"]),
        ("intermetallic, other", ["intermetallic/other", "chalcogenide", "element"])]
FAM_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#c3c2b7"]      # palette slots 1-4 + neutral
HULL_BINS = [(0, 0, "on hull"), (0, 0.025, "0–25"), (0.025, 0.05, "25–50"), (0.05, 0.08, "50–80")]
HULL_COL = ["#0d366b", "#256abf", "#6da7ec", "#b7d3f6"]                 # blue ramp, dark = most stable


def hull_chem():
    lib["family"] = lib.pretty_formula.map(family)
    groups = [("min_min_min", "reference (min, min, min)"), ("min_1.4_max", "photovoltaic-like (min, 1.4, max)"),
              ("min_max_max", "stiff wide-gap (min, max, max)"), ("min_min_max", "stiff conductor (min, min, max)")]
    rows = []
    for obj, gname in groups:
        true = F[f"{obj}|MEX-Multi|{seeds[0]}"]["true"]
        rows.append((gname, "true front", true))
        for a in ARMS:
            sel = [r for s in seeds for r in F[f"{obj}|{a}|{s}"]["selected"]]   # with multiplicity
            rows.append((gname, a, sel))
    rows.append(("", "library", list(lib.index)))

    def hull_fracs(ix):
        e = lib.loc[ix].e_above_hull.values
        return [np.mean(e == 0), np.mean((e > 0) & (e <= .025)), np.mean((e > .025) & (e <= .05)), np.mean(e > .05)]

    def fam_fracs(ix):
        f = lib.loc[ix].family.values
        return [np.isin(f, members).mean() for _, members in FAMS]

    ypos, labels, y = [], [], 0
    for i, (g, name, _) in enumerate(rows):
        if i and g != rows[i - 1][0]:
            y += 0.8
        ypos.append(y)
        labels.append(name)
        y += 1
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.4), sharey=True)
    for ax, fn, cols, names, title in [
            (axes[0], hull_fracs, HULL_COL, [b[2] for b in HULL_BINS], "(a) energy above hull (meV/atom)"),
            (axes[1], fam_fracs, FAM_COL, [f[0] for f in FAMS], "(b) chemical family")]:
        for yy, (_, _, ix) in zip(ypos, rows):
            left = 0
            for v, c in zip(fn(ix), cols):
                ax.barh(yy, 100 * v, left=left, color=c, height=0.78, edgecolor="white", lw=1)
                left += 100 * v
        for c, n in zip(cols, names):
            ax.barh(np.nan, 0, color=c, label=n)
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of selected structures (%)")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3 if len(names) > 4 else 4,
                  fontsize=7.5, handlelength=1.2, columnspacing=0.9)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    gy = {}
    for (g, _, _), yy in zip(rows, ypos):
        gy.setdefault(g, []).append(yy)
    for g, ys in gy.items():
        if g:
            axes[0].annotate(g, (0, min(ys) - 0.62), xycoords=("axes fraction", "data"), fontsize=7.5,
                             color=INK2, annotation_clip=False)
    fig.tight_layout()
    fig.savefig(OUT / "hull_chemistry.pdf")
    fig.savefig(OUT / "hull_chemistry.png", dpi=200)
    plt.close(fig)


def main():
    global RES, OUT, df, lib, F, seeds, NS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results/screening")
    ap.add_argument("--out-dir", default="results/screening/figures")
    args = ap.parse_args()
    RES, OUT = Path(args.results_dir), Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RES / "per_seed.csv")
    lib = pd.read_csv(RES / "library_filtered_annotated.csv", index_col=0)
    F = json.load(open(RES / "fronts.json"))
    seeds = sorted(df.seed.astype(str).unique())
    NS = len(seeds)
    sweep()
    hits()
    hull_chem()
    print("figures in", OUT)


if __name__ == "__main__":
    main()
