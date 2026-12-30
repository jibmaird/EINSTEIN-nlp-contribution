#!/usr/bin/env python3
"""
What if the classifiers were removed and every report counted as positive?

Reproduces Table S7 and the "No report classification" paragraph of
Section 4.3.

This is the unrestricted counterpart of experiments/upper_bound.py. The upper
bound adds reports only for patients with a missed gold episode, so that no
existing true positive can be lost. Here every histopathology, CT or PET
report in all_db_tests.csv becomes a positive test, for every patient, which is
what a pipeline with no report classification would feed to episode detection.

Two effects follow. False positives rise sharply, mostly from histopathology:
unfiltered CT and PET are largely absorbed by the imaging-only filter, which
does not cover histopathology. Sensitivity can also fall, because an earlier
report can re-date an episode outside the +/-30-day matching window.

An added report copies its other fields from a real positive report of the
same modality, with that modality's most common infection site. For
histopathology a non-sterile specimen is used where there is one: sterility
varies by specimen and cannot be known for a report that was never flagged.

Usage:
    python -m experiments.no_classification --data synthetic/out --outdir results/
"""

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.ablation import MONTHS_IN_STUDY, run_condition  # noqa: E402
from experiments.offline import (  # noqa: E402
    load_combine_tests, load_evaluate, load_test_type_map,
)

HISTO, CT, PET = "9", "14", "15"
NON_STERILE = "2"

# (key, label, modalities excluded, modalities where every report is positive)
CONDITIONS = [
    ("baseline",  "Baseline",                    [], []),
    ("no_nlp",    "No NLP tests",                [HISTO, CT, PET], []),
    ("all_histo", "All histopathology positive", [], [HISTO]),
    ("all_ct",    "All CT positive",             [], [CT]),
    ("all_pet",   "All PET positive",            [], [PET]),
    ("all_nlp",   "All three positive",          [], [HISTO, CT, PET]),
]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r), r.fieldnames


def template(positives, mod):
    """Fields for an added report of this modality (see module docstring)."""
    rows = [r for r in positives if r["t1.order_type_id"] == mod]
    if not rows:
        sys.exit(f"No positive report of order type {mod} to use as a template")
    site, site_id = Counter(
        (r["infection_site_name"], r["final_infection_site_id"])
        for r in rows).most_common(1)[0][0]
    if mod == HISTO:
        rows = [r for r in rows if r["t1.is_sterile"] == NON_STERILE] or rows
    return dict(rows[0], **{"infection_site_name": site,
                            "final_infection_site_id": site_id,
                            "t1.encounter_id": "", "t1.order_id": ""})


def add_all_reports(positives, all_tests, mods):
    """Positive tests plus every other report of the given modalities."""
    seen = {r["t1.test_id"] for r in positives}
    base = {mod: template(positives, mod) for mod in mods}
    rows = list(positives)
    for t in all_tests:
        if t["order_type"] in base and t["test_id"] not in seen:
            seen.add(t["test_id"])
            rows.append(dict(base[t["order_type"]], **{
                "t1.test_id": t["test_id"], "t1.patient_id": t["patient_id"],
                "t1.collection_date": t["test_date"]}))
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory of input CSVs")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    data, out = Path(args.data).resolve(), Path(args.outdir).resolve()
    work = out / "no_classification"

    combine, ev = load_combine_tests(), load_evaluate()
    tmap, orders = load_test_type_map(data)

    def load_gold():
        return ev.date_filter(
            ev.read_dict("patient_id", str(data / "gold_standard.csv")),
            "%d/%m/%Y")

    n_gold = sum(len(v) for v in load_gold().values())
    positives, cols = read_csv(data / "tmp_merged2.csv")
    all_tests, _ = read_csv(data / "all_db_tests.csv")

    rows = []
    for key, label, exclude, mods in CONDITIONS:
        print(f"  {label} ...", flush=True)
        src = work / key / "input"
        src.mkdir(parents=True, exist_ok=True)
        with open(src / "tmp_merged2.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(add_all_reports(positives, all_tests, mods))
        shutil.copy(data / "all_db_tests.csv", src / "all_db_tests.csv")
        r = run_condition(key, exclude, src, work, combine, ev, tmap, orders,
                          load_gold)
        det = r["tp"] + r["fp"]
        r.update(label=label,
                 sensitivity=100.0 * r["tp"] / n_gold if n_gold else 0.0,
                 precision=100.0 * r["tp"] / det if det else 0.0,
                 fp_per_month=r["fp"] / MONTHS_IN_STUDY)
        rows.append(r)

    print(f"\n{'Condition':<30}{'Tests':>8}{'Episodes':>10}{'TP':>5}{'FN':>5}"
          f"{'FP':>7}{'Sens %':>9}{'Prec %':>9}{'FP/month':>10}")
    for r in rows:
        print(f"{r['label']:<30}{r['input']:>8}{r['episodes']:>10}{r['tp']:>5}"
              f"{r['fn']:>5}{r['fp']:>7}{r['sensitivity']:>9.2f}"
              f"{r['precision']:>9.2f}{r['fp_per_month']:>10.1f}")

    fields = ["key", "label", "input", "episodes", "tp", "fn", "fp",
              "sensitivity", "precision", "fp_per_month"]
    path = out / "no_classification.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
