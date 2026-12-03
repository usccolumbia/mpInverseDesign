"""Band-gap error on the held-out library, split by the DFT band gap.

On the library restricted to physical bulk moduli (1-600 GPa), for every variant
and seed: MAE and mean signed error (bias = predicted - DFT; negative means the
gap is predicted too small) in each band-gap range, and the share of metals
(DFT gap exactly 0) predicted with a gap above --metal-threshold eV.

Outputs (in --out-dir):
  gap_error_by_range.csv   one row per variant x seed x range
  gap_error_summary.csv    mean over seeds per variant x range
  metal_gap_share.csv      share of metals predicted above the threshold, per variant

Run from the repository root:
  python scripts/eval/gap_error_by_range.py --seeds 0 1 2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screening_metrics import ARMS, load  # noqa: E402

BINS = [("metal (E_g = 0)", None, None), ("0 < E_g <= 1", 0, 1), ("1 < E_g <= 2", 1, 2),
        ("2 < E_g <= 3", 2, 3), ("3 < E_g <= 5", 3, 5), ("E_g > 5", 5, np.inf)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    ap.add_argument("--kmin-gpa", type=float, default=1.0)
    ap.add_argument("--kmax-gpa", type=float, default=600.0)
    ap.add_argument("--metal-threshold", type=float, default=1.0)
    ap.add_argument("--out-dir", default="results/screening")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = np.log10(args.kmin_gpa), np.log10(args.kmax_gpa)

    rows, metal = [], []
    for a in ARMS:
        for s in args.seeds:
            got = load(args.runs_dir, a, s)
            if got is None:
                print(f"[missing] {a} seed {s}")
                continue
            pr, gt = got
            keep = (gt[:, 2] >= lo) & (gt[:, 2] <= hi)
            pr, gt = pr[keep], gt[keep]
            for name, b0, b1 in BINS:
                m = gt[:, 1] == 0 if b0 is None else (gt[:, 1] > b0) & (gt[:, 1] <= b1)
                e = pr[m, 1] - gt[m, 1]
                rows.append(dict(arm=a, seed=s, gap_range=name, n=int(m.sum()),
                                 mae=float(np.abs(e).mean()), bias=float(e.mean())))
            m = gt[:, 1] == 0
            metal.append(dict(arm=a, seed=s, n_metals=int(m.sum()),
                              share_predicted_above=float(100 * (pr[m, 1] > args.metal_threshold).mean())))

    df = pd.DataFrame(rows)
    df.to_csv(out / "gap_error_by_range.csv", index=False)
    order = {n: i for i, (n, _, _) in enumerate(BINS)}
    summ = (df.groupby(["gap_range", "arm"], sort=False).agg(n=("n", "first"), mae=("mae", "mean"), bias=("bias", "mean"))
            .reset_index())
    summ["o"] = summ.gap_range.map(order)
    summ = summ.sort_values(["o", "arm"]).drop(columns="o")
    summ.to_csv(out / "gap_error_summary.csv", index=False)
    mg = pd.DataFrame(metal)
    mg.to_csv(out / "metal_gap_share.csv", index=False)

    wide = summ.pivot(index="gap_range", columns="arm", values=["mae", "bias"]).loc[[b[0] for b in BINS]]
    wide = wide.reindex(columns=pd.MultiIndex.from_product([["mae", "bias"], ARMS]))
    print(wide.round(3).to_string())
    print(f"\nmetals predicted with E_g > {args.metal_threshold} eV (%), mean over seeds:")
    print(mg.groupby("arm", sort=False).share_predicted_above.mean().round(1).to_string())


if __name__ == "__main__":
    main()
