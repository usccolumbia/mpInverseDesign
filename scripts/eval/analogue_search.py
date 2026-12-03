"""Analogue search: does an embedding retrieve pool structures that match a known
material on all of its properties at once?

For each of the 250 test queries and each embedding, the 30 retrieved neighbors
(10 per seed x 3 seeds, from embed_and_match_alex_v3.py / _single.py) are
compared with the query. A neighbor is a three-property analogue if it lies
within 0.1 eV/atom in formation energy, 0.3 eV in band gap (two metals always
match) and 0.1 in log10 K_VRH of the query. Only neighbors for which the query
and the neighbor carry every label can be judged.

  precision   share of the judged neighbors that are analogues (95% bootstrap
              interval over queries)
  hit rate    share of queries with at least one analogue, among the queries
              with at least one judged neighbor

The count is repeated with formation energy and band gap only, and at a tighter
(0.05, 0.15, 0.05) and looser (0.2, 0.5, 0.2) tolerance. Random retrieval
(30 uniform pool structures per query, 200 draws) is the baseline.

Outputs (in --out-dir):
  analogue_search.csv      precision, interval, per-seed precision and hit rate
                           at the main tolerance, per embedding
  analogue_tolerance.csv   judged neighbors per query, queries with one, and
                           precision at the three tolerances, per embedding

Run from the repository root after the retrieval step (README, step 4):
  python scripts/eval/analogue_search.py --runs-dir runs --seeds 0 1 2
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EMB = {  # embedding -> run name; the match table is runs/<run>_seed<s>/<match-subdir>/test_alex_match_table.csv
    "MEX-Eform": "mex_single_eform", "MEX-Eg": "mex_single_bandgap", "MEX-KVRH": "mex_single_gvrh",
    "MEX-Multi": "mex_multi",
    "ERM-Eform": "erm_single_eform", "ERM-Eg": "erm_single_bandgap", "ERM-KVRH": "erm_single_gvrh",
    "ERM-Multi": "erm_multi",
}
MAIN = dict(eform=0.1, gap=0.3, k=0.1)
TOLS = [("tight", dict(eform=0.05, gap=0.15, k=0.05)), ("main", MAIN), ("loose", dict(eform=0.2, gap=0.5, k=0.2))]
THREE, TWO = ["eform", "gap", "k"], ["eform", "gap"]


def _norm_cols(t):
    ren = {}
    for c in t.columns:
        if c.startswith("test_y_eform"):
            ren[c] = "q_eform"
        elif c.startswith("test_y_bandgap"):
            ren[c] = "q_gap"
        elif c.startswith("test_y_gvrh"):
            ren[c] = "q_k"
        elif c.startswith("alex_formation_energy"):
            ren[c] = "n_eform"
        elif c.startswith("alex_dft_band_gap"):
            ren[c] = "n_gap"
        elif c.startswith("alex_log10_bulk_modulus"):
            ren[c] = "n_k"
    return t.rename(columns=ren)


def load(runs_dir, run, seeds, subdir):
    parts = []
    for i, s in enumerate(seeds):
        f = Path(runs_dir) / f"{run}_seed{s}" / subdir / "test_alex_match_table.csv"
        assert f.exists(), f"missing {f}"
        parts.append(_norm_cols(pd.read_csv(f)).assign(seed=i))
    return pd.concat(parts, ignore_index=True)


def is_analog(t, tol, props):
    """Per row: 1 if the neighbor is within tolerance of the query on every property,
    0 if not, NaN if a needed label is missing."""
    ok = np.ones(len(t), bool)
    usable = np.ones(len(t), bool)
    for p in props:
        qv, nv = t[f"q_{p}"].values, t[f"n_{p}"].values
        usable &= np.isfinite(qv) & np.isfinite(nv)
        if p == "gap":  # metals: both exactly zero counts as a match
            ok &= (np.abs(qv - nv) <= tol[p]) | ((qv == 0) & (nv == 0))
        else:
            ok &= np.abs(qv - nv) <= tol[p]
    out = ok.astype(float)
    out[~usable] = np.nan
    return out


def score(t, tol, props):
    a = is_analog(t, tol, props)
    per_q = t.assign(analog=a).groupby("test_material_id").analog.agg(["sum", "count"])
    per_q = per_q[per_q["count"] > 0]
    return dict(precision=float(np.nansum(a) / np.isfinite(a).sum()),
                hit_rate=float((per_q["sum"] > 0).mean()), n_queries=int(len(per_q)))


def judged(t, props):
    """Mean number of judged neighbors per query, and number of queries with at least one."""
    usable = np.ones(len(t), bool)
    for p in props:
        usable &= np.isfinite(t[f"q_{p}"].values) & np.isfinite(t[f"n_{p}"].values)
    g = pd.Series(usable).groupby(t.test_material_id.values).sum()
    return float(g.mean()), int((g > 0).sum())


def boot_precision(t, tol, props, n=2000, seed=0):
    """95% interval of the precision, resampling queries (the independent units)."""
    a = is_analog(t, tol, props)
    g = pd.DataFrame({"q": t.test_material_id.values, "a": a}).dropna().groupby("q").a.agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n, len(g)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def per_seed_precision(t, tol, props):
    out = []
    for _, ts in t.groupby("seed"):
        a = is_analog(ts, tol, props)
        out.append(float(np.nansum(a) / np.isfinite(a).sum()))
    return out


def random_baseline(queries, pool, tol, props, k=30, draws=200, seed=42):
    rng = np.random.default_rng(seed)
    prec, hit, jpq, jq = [], [], [], []
    for _ in range(draws):
        idx = rng.integers(0, len(pool), size=(len(queries), k))
        rows = pool.iloc[idx.ravel()].reset_index(drop=True)
        q = queries.loc[queries.index.repeat(k)].reset_index()
        t = pd.concat([q, rows[["n_eform", "n_gap", "n_k"]]], axis=1)
        r = score(t, tol, props)
        prec.append(r["precision"])
        hit.append(r["hit_rate"])
        a, b = judged(t, props)
        jpq.append(a)
        jq.append(b)
    return dict(precision=float(np.mean(prec)), ci=[float(np.percentile(prec, 2.5)), float(np.percentile(prec, 97.5))],
                hit_rate=float(np.mean(hit)), judged_per_query=float(np.mean(jpq)), judged_queries=float(np.mean(jq)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--match-subdir", default="alex_match")
    ap.add_argument("--pool-csv", default="data/labels/retrieval_pool.csv")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--out-dir", default="results/analogue_search")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pool = pd.read_csv(args.pool_csv).rename(columns={"formation_energy_per_atom": "n_eform",
                                                      "dft_band_gap": "n_gap", "log10_bulk_modulus": "n_k"})
    tables = {name: load(args.runs_dir, run, args.seeds, args.match_subdir) for name, run in EMB.items()}
    queries = tables["MEX-Multi"].groupby("test_material_id")[["q_eform", "q_gap", "q_k"]].first()

    rows = []
    rb3 = random_baseline(queries, pool, MAIN, THREE, draws=args.draws)
    rb2 = random_baseline(queries, pool, MAIN, TWO, draws=args.draws)
    rows.append(dict(embedding="Random", precision_3prop=100 * rb3["precision"],
                     ci_low=100 * rb3["ci"][0], ci_high=100 * rb3["ci"][1], per_seed_3prop="",
                     hit_rate_3prop=100 * rb3["hit_rate"], precision_eform_gap=100 * rb2["precision"]))
    for name, t in tables.items():
        r3, r2 = score(t, MAIN, THREE), score(t, MAIN, TWO)
        lo, hi = boot_precision(t, MAIN, THREE)
        rows.append(dict(embedding=name, precision_3prop=100 * r3["precision"], ci_low=100 * lo, ci_high=100 * hi,
                         per_seed_3prop=" ".join(f"{100 * v:.1f}" for v in per_seed_precision(t, MAIN, THREE)),
                         hit_rate_3prop=100 * r3["hit_rate"], precision_eform_gap=100 * r2["precision"]))
    main_df = pd.DataFrame(rows)
    main_df.to_csv(out / "analogue_search.csv", index=False, float_format="%.2f")

    trows = []
    for name in ["Random"] + list(EMB):
        if name == "Random":
            jpq, jq = rb3["judged_per_query"], rb3["judged_queries"]
        else:
            jpq, jq = judged(tables[name], THREE)
        r = dict(embedding=name, judged_per_query=jpq, queries_with_judged=jq)
        for tn, tol in TOLS:
            for props, lab in [(THREE, "3prop"), (TWO, "eform_gap")]:
                if name == "Random":
                    v = random_baseline(queries, pool, tol, props, draws=args.draws)["precision"]
                else:
                    v = score(tables[name], tol, props)["precision"]
                r[f"precision_{lab}_{tn}"] = 100 * v
        trows.append(r)
    tol_df = pd.DataFrame(trows)
    tol_df.to_csv(out / "analogue_tolerance.csv", index=False, float_format="%.2f")

    print(main_df.round(1).to_string(index=False))
    print()
    print(tol_df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
