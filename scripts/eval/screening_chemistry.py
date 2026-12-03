"""Chemistry of the screening results.

Reads fronts.json and library_filtered_annotated.csv written by
screening_metrics.py and writes, in the same directory:

  candidates_<objective>.csv  every true-front structure with formula, space
                              group, DFT values, hull energy, and the number of
                              seeds in which each variant's predicted front
                              contains it
  chemistry.csv               metal / on-hull / anion-family / crystal-system
                              shares of each true front, of each variant's
                              selected set (pooled over seeds), and of the library

Run from the repository root:
  python scripts/eval/screening_chemistry.py --results-dir results/screening
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from pymatgen.core import Composition
from pymatgen.symmetry.groups import SpaceGroup

ARMS = ["MEX-Single", "MEX-Multi", "ERM-Single", "ERM-Multi"]
FOCUS = ["min_min_min", "min_1.4_max", "min_max_max", "min_min_max", "min_max_min"]
HALO = {"Cl", "Br", "I"}
CHALC = {"S", "Se", "Te"}


def family(formula):
    el = {e.symbol for e in Composition(formula).elements}
    if el <= {"O"} or len(el) == 1:
        return "element"
    if "F" in el and "O" in el:
        return "oxyfluoride"
    if "N" in el and "O" in el:
        return "oxynitride"
    if "F" in el:
        return "fluoride"
    if el & HALO:
        return "other halide"
    if "O" in el:
        return "oxide"
    if "N" in el:
        return "nitride"
    if el & CHALC:
        return "chalcogenide"
    return "intermetallic/other"


def crystal_system(n):
    n = int(n)
    for hi, name in [(2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"),
                     (142, "tetragonal"), (167, "trigonal"), (194, "hexagonal"), (230, "cubic")]:
        if n <= hi:
            return name


def sg_symbol(n):
    try:
        return SpaceGroup.from_int_number(int(n)).symbol
    except Exception:
        return str(int(n))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results/screening")
    res = Path(ap.parse_args().results_dir)

    lib = pd.read_csv(res / "library_filtered_annotated.csv", index_col=0)
    F = json.load(open(res / "fronts.json"))
    seeds = sorted({k.split("|")[2] for k in F})
    lib["family"] = lib.pretty_formula.map(family)
    lib["crystal_system"] = lib["spacegroup.number"].map(crystal_system)
    lib["sg_symbol"] = lib["spacegroup.number"].map(sg_symbol)
    lib["K_GPa"] = lib.k_vrh_gpa

    def summarize(rows, obj, who):
        s = lib.loc[rows]
        d = dict(objective=obj, set=who, n=len(s), metal=(s.band_gap == 0).mean(),
                 on_hull=(s.e_above_hull == 0).mean(), ehull_mean_meV=1000 * s.e_above_hull.mean())
        for fam, v in s.family.value_counts(normalize=True).items():
            d[f"fam:{fam}"] = v
        for cs, v in s.crystal_system.value_counts(normalize=True).items():
            d[f"cs:{cs}"] = v
        return d

    chem = []
    for obj in FOCUS:
        true = F[f"{obj}|MEX-Multi|{seeds[0]}"]["true"]
        t = lib.loc[true].copy()
        for a in ARMS:
            t[a] = [sum(r in F[f"{obj}|{a}|{s}"]["hits"] for s in seeds) for r in true]
        t["any_variant_seeds"] = t[ARMS].sum(axis=1)
        t = t.sort_values(["MEX-Multi", "any_variant_seeds", "formation_energy_per_atom"],
                          ascending=[False, False, True])
        cols = ["material_id", "pretty_formula", "sg_symbol", "spacegroup.number", "crystal_system",
                "family", "formation_energy_per_atom", "band_gap", "K_GPa", "e_above_hull"] + ARMS
        t[cols].to_csv(res / f"candidates_{obj}.csv", index=False)

        chem.append(summarize(true, obj, "true front"))
        for a in ARMS:
            sel = sorted({r for s in seeds for r in F[f"{obj}|{a}|{s}"]["selected"]})
            chem.append(summarize(sel, obj, f"{a} selected (union over seeds)"))
    chem.append(summarize(list(lib.index), "library", "library"))
    c = pd.DataFrame(chem).fillna(0)
    c.to_csv(res / "chemistry.csv", index=False)
    fam_cols = [k for k in c.columns if k.startswith("fam:")]
    print(c[["objective", "set", "n", "metal", "on_hull", "ehull_mean_meV"] + fam_cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
