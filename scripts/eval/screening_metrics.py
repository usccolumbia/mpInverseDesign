"""Screening metrics on the held-out library, per variant, seed and objective.

The library is restricted to physical bulk moduli (1-600 GPa, 4,773 structures).
For every objective, each variant's predicted Pareto front is compared with the
front obtained from the DFT values:

  front size, recovered, recall, precision, F1 (per seed), enrichment, IGD+,
  HV ratio, recall@N and precision@N at a matched shortlist size N (the mean
  predicted-front size over all runs of that objective; structures ranked by
  non-domination rank, then crowding distance), and the energy above the convex
  hull of the selected structures.

Objectives, in the order (E_form, E_g, K_VRH):
  the four conventions      (min, min, min) reference, (min, |E_g-1.4|, max),
                            (min, max, max), (min, min, max)
  compliant wide-gap        (min, max, min)
  band-gap sweep            (min, |E_g - t|, max) for t = 0.5, 1, 1.4, 2, 3, 4 eV
  bulk-modulus sweep        (min, |E_g - 1.4|, |log10 K_VRH - log10 K|)
                            for K = 10, 30, 100, 300 GPa

Front construction, IGD+ and HV are imported unchanged from
code/compare_pareto_erm_vs_mex.py.

Outputs (in --out-dir):
  per_seed.csv                       one row per objective x variant x seed
  SUMMARY.md                         mean +/- std over seeds, per objective
  fronts.json                        library rows of the true, predicted and top-N sets
  library_filtered_annotated.csv     the filtered library with formula, space group, hull energy
  library_baseline.json              library size and hull statistics

Run from the repository root after the held-out predictions exist:
  python scripts/eval/screening_metrics.py --seeds 0 1 2
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, "code")
from compare_pareto_erm_vs_mex import (apply_directions, fast_non_dominated_front,  # noqa: E402
                                       front_metrics)

PROPS = ["eform", "bandgap", "gvrh"]
ARMS = ["MEX-Single", "MEX-Multi", "ERM-Single", "ERM-Multi"]
HELDOUT = "results_heldout/results/*/ocp_predictions.npz"
PATTERNS = {  # kind, pattern relative to --runs-dir
    "MEX-Single": ("triple", "mex_single_{prop}_seed{seed}/" + HELDOUT),
    "MEX-Multi": ("single", "mex_multi_seed{seed}/" + HELDOUT),
    "ERM-Single": ("triple", "erm_single_{prop}_seed{seed}/" + HELDOUT),
    "ERM-Multi": ("single", "erm_multi_seed{seed}/" + HELDOUT),
}

OBJECTIVES = {
    "min_min_min": ["min", "min", "min"],
    "min_1.4_max": ["min", "1.4", "max"],
    "min_max_max": ["min", "max", "max"],
    "min_min_max": ["min", "min", "max"],
    "min_max_min": ["min", "max", "min"],
}
GAP_TARGETS = [0.5, 1.0, 1.4, 2.0, 3.0, 4.0]   # eV, bulk modulus maximized
K_TARGETS = [10, 30, 100, 300]                # GPa, band gap at 1.4 eV
for t in GAP_TARGETS:
    OBJECTIVES[f"gap{t:g}_kmax"] = ["min", f"{t}", "max"]
for k in K_TARGETS:
    OBJECTIVES[f"gap1.4_k{k}"] = ["min", "1.4", f"{np.log10(k)}"]


def newest(pattern):
    hits = glob.glob(pattern)
    return sorted(hits, key=lambda f: Path(f).stat().st_mtime)[-1] if hits else None


def read(path, prop):
    d = np.load(path, allow_pickle=True)
    key = f"y_{prop}" if f"y_{prop}" in d.files else "y"
    ids = np.array([str(s) for s in np.asarray(d["ids"]).reshape(-1)])
    return ids, np.asarray(d[key], float).reshape(-1), np.asarray(d[f"{key}_gts"], float).reshape(-1)


def load(runs_dir, arm, seed):
    """(preds (N,3), DFT values (N,3)) of one variant and seed, or None if a file is missing."""
    kind, pat = PATTERNS[arm]
    if kind == "single":
        f = newest(str(Path(runs_dir) / pat.format(seed=seed)))
        if f is None:
            return None
        cols = [read(f, p) for p in PROPS]
    else:
        fs = [newest(str(Path(runs_dir) / pat.format(prop=p, seed=seed))) for p in PROPS]
        if any(f is None for f in fs):
            return None
        cols = [read(f, p) for f, p in zip(fs, PROPS)]
    common = set(cols[0][0])
    for c in cols[1:]:
        common &= set(c[0])
    order = [i for i in cols[0][0] if i in common]
    pr, gt = np.empty((len(order), 3)), np.empty((len(order), 3))
    for k, (ids, p, g) in enumerate(cols):
        pos = {s: j for j, s in enumerate(ids)}
        ix = np.array([pos[s] for s in order])
        pr[:, k], gt[:, k] = p[ix], g[ix]
    return pr, gt


def library(lib_csv, mp20_csv):
    lib = pd.read_csv(lib_csv)
    mp = pd.read_csv(mp20_csv, usecols=["material_id", "pretty_formula", "e_above_hull",
                                        "spacegroup.number", "elements"])
    return lib.merge(mp, on="material_id", how="left")


def map_rows(gt, tree):
    """Library row of each prediction, by its DFT triple (must match exactly)."""
    d, ix = tree.query(gt)
    assert d.max() < 1e-3, f"triple match failed, max distance {d.max()}"
    assert len(set(ix)) == len(ix), "two predictions mapped to one library row"
    return ix


def nsga_rank(costs, n_take):
    """Indices of the n_take best rows: non-domination rank, then crowding distance."""
    remaining = np.arange(len(costs))
    chosen = []
    while len(chosen) < n_take and len(remaining):
        f = fast_non_dominated_front(costs[remaining])
        layer = remaining[f]
        need = n_take - len(chosen)
        if len(layer) <= need:
            chosen += layer.tolist()
        else:
            c = costs[layer]
            cd = np.zeros(len(layer))
            for m in range(c.shape[1]):
                o = np.argsort(c[:, m], kind="stable")
                span = c[o[-1], m] - c[o[0], m]
                cd[o[0]] = cd[o[-1]] = np.inf
                if span > 0 and len(layer) > 2:
                    cd[o[1:-1]] += (c[o[2:], m] - c[o[:-2], m]) / span
            chosen += layer[np.argsort(-cd, kind="stable")[:need]].tolist()
        remaining = remaining[~f]
    return np.array(chosen)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--library", default="data/labels/heldout_library.csv")
    ap.add_argument("--mp20-csv", default="data/all_with_180.csv",
                    help="MP20 table with pretty_formula, e_above_hull, spacegroup.number, elements")
    ap.add_argument("--kmin-gpa", type=float, default=1.0)
    ap.add_argument("--kmax-gpa", type=float, default=600.0)
    ap.add_argument("--out-dir", default="results/screening")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    lib = library(args.library, args.mp20_csv)
    tree = cKDTree(lib[["formation_energy_per_atom", "band_gap", "k_vrh_log10"]].values)
    lo, hi = np.log10(args.kmin_gpa), np.log10(args.kmax_gpa)

    runs = {}
    for arm in ARMS:
        for s in args.seeds:
            got = load(args.runs_dir, arm, s)
            if got is None:
                print(f"[missing] {arm} seed {s}")
                continue
            pr, gt = got
            rows = map_rows(gt, tree)
            keep = (gt[:, 2] >= lo) & (gt[:, 2] <= hi)
            runs[(arm, s)] = (pr[keep], gt[keep], rows[keep])
    assert runs, "no held-out predictions found under " + args.runs_dir
    print("loaded:", sorted(runs))

    libsets = {k: frozenset(v[2]) for k, v in runs.items()}
    assert len(set(libsets.values())) == 1, "runs disagree on the filtered library"
    n_lib = len(next(iter(runs.values()))[2])
    print("filtered library size:", n_lib)

    recs, fronts = [], {}
    for oname, dirs in OBJECTIVES.items():
        for (arm, s), (pr, gt, rows) in runs.items():
            m = front_metrics(pr, gt, dirs)
            P, R = m["precision"], m["recall"]
            f1 = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
            sel_rows = rows[m["model_front"]]
            eh = lib.e_above_hull.values[sel_rows]
            recs.append(dict(objective=oname, arm=arm, seed=s, n=m["n"], true_front=m["n_true"],
                             front=m["n_model"], recovered=m["hit"], recall=100 * R,
                             precision=100 * P, f1=100 * f1, enrichment=m["enrichment"],
                             igd_plus=m["igd_plus"], hv_ratio=m["hv_ratio"],
                             ehull_mean=float(eh.mean()) if len(eh) else np.nan,
                             ehull_median=float(np.median(eh)) if len(eh) else np.nan,
                             frac_on_hull=float((eh == 0).mean()) if len(eh) else np.nan))
            fronts[(oname, arm, s)] = dict(selected=sel_rows.tolist(), true=rows[m["true_front"]].tolist(),
                                           hits=rows[m["model_front"] & m["true_front"]].tolist())
    df = pd.DataFrame(recs)

    # matched shortlist size: N = mean predicted-front size over all runs of the objective
    mrecs = []
    for oname, dirs in OBJECTIVES.items():
        Nm = int(round(df[df.objective == oname].front.mean()))
        for (arm, s), (pr, gt, rows) in runs.items():
            true = fast_non_dominated_front(apply_directions(gt, dirs))
            take = nsga_rank(apply_directions(pr, dirs), Nm)
            hit = int(true[take].sum())
            mrecs.append(dict(objective=oname, arm=arm, seed=s, N=Nm, hits_at_N=hit,
                              recall_at_N=100 * hit / true.sum(), precision_at_N=100 * hit / Nm))
            fronts[(oname, arm, s)]["topN"] = rows[take].tolist()
    df = df.merge(pd.DataFrame(mrecs), on=["objective", "arm", "seed"])
    df.to_csv(out / "per_seed.csv", index=False)

    filt_rows = sorted(next(iter(libsets.values())))
    base = lib.iloc[filt_rows]
    json.dump(dict(n_library=n_lib, ehull_library_mean=float(base.e_above_hull.mean()),
                   ehull_library_frac_on_hull=float((base.e_above_hull == 0).mean()),
                   seeds=sorted({s for _, s in runs})),
              open(out / "library_baseline.json", "w"), indent=1)
    json.dump({"|".join(k): v for k, v in fronts.items()}, open(out / "fronts.json", "w"))
    base.to_csv(out / "library_filtered_annotated.csv", index=True)

    def ms(x):
        x = np.asarray(x, float)
        return f"{x.mean():.1f} ± {x.std():.1f}"
    lines = [f"Held-out library: {n_lib} structures; seeds {', '.join(args.seeds)}; mean ± population std.", ""]
    for oname in OBJECTIVES:
        sub = df[df.objective == oname]
        lines.append(f"## {oname}  |F*|={sub.true_front.iloc[0]}  N={sub.N.iloc[0]}")
        lines.append("| variant | front | recovered/seed | recall | precision | F1 | enrichment | IGD+ | HV ratio | "
                     "recall@N | precision@N | E_hull mean (meV/atom) | on hull |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in ARMS:
            a = sub[sub.arm == arm]
            if a.empty:
                continue
            lines.append(f"| {arm} | {ms(a.front)} | {','.join(map(str, a.recovered))} | {ms(a.recall)} | "
                         f"{ms(a.precision)} | {ms(a.f1)} | {a.enrichment.mean():.1f} | "
                         f"{a.igd_plus.mean():.4f} | {a.hv_ratio.mean():.4f} | {ms(a.recall_at_N)} | "
                         f"{ms(a.precision_at_N)} | {1000 * a.ehull_mean.mean():.1f} | "
                         f"{100 * a.frac_on_hull.mean():.0f}% |")
        lines.append("")
    (out / "SUMMARY.md").write_text("\n".join(lines))
    print("wrote", out / "per_seed.csv", "and", out / "SUMMARY.md")


if __name__ == "__main__":
    main()
