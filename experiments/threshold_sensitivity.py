#!/usr/bin/env python3
"""
Sensitivity of episode detection to the CT and PET classifier thresholds.

Reproduces Table S9 and the "Production thresholds" paragraph of Section 4.5.

The deployed CT and PET classifiers flag a report as positive when its
predicted probability exceeds a fixed threshold (0.4 for CT, 0.8 for PET).
This applies other thresholds to the same saved probabilities, rebuilds the
episodes with the unmodified algorithm, and matches them against the gold
standard. Histopathology and the structured tests are unchanged.

For each setting, reports no longer above the threshold are dropped from the
positive tests and reports newly above it are added. Classifiers identify no
organism, so an added report copies its other fields from an existing positive
report of the same modality; its patient and date come from all_db_tests.csv.

Flagging more reports does not always find more episodes. An added report can
re-date or merge an existing episode and move it outside the +/-30-day
matching window, so the number of true positives can fall.

This is a check on the deployed configuration, not a way to choose a threshold:
picking the best row would be tuning on the evaluation data.

Usage:
    python -m experiments.threshold_sensitivity --data synthetic/out --outdir results/
"""

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.ablation import run_condition  # noqa: E402
from experiments.offline import (  # noqa: E402
    load_combine_tests, load_evaluate, load_test_type_map,
)

CT, PET = "14", "15"
DEPLOYED = {CT: 0.4, PET: 0.8}
# F1-optimal on the PET classifier's development set; reported as 0.39.
PET_CALIBRATED = 0.38973581863145196

SETTINGS = (
    [("deployed", 0.4, 0.8)]
    + [("CT varied", ct, 0.8) for ct in (0.2, 0.3, 0.5, 0.6, 0.7, 0.8)]
    + [("PET varied", 0.4, pet) for pet in (PET_CALIBRATED, 0.5, 0.6, 0.7, 0.9)]
    + [("both varied", ct, pet) for ct, pet in (
        (0.3, 0.7), (0.5, PET_CALIBRATED), (0.5, 0.5), (0.5, 0.7), (0.5, 0.9))]
)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r), r.fieldnames


def load_scores(path):
    """Return {modality: [(test_id, probability), ...]}, one entry per report."""
    scores = {CT: [], PET: []}
    for r in read_csv(path)[0]:
        if r["order_type_id"] in scores:
            scores[r["order_type_id"]].append((r["test_id"], float(r["y_proba"])))
    return scores


def flagged(scores, threshold):
    return {tid for tid, p in scores if p > threshold}


def check_deployed(positives, scores):
    """The deployed thresholds must reproduce the positive tests exactly."""
    for mod, name in ((CT, "CT"), (PET, "PET")):
        have = {r["t1.test_id"] for r in positives if r["t1.order_type_id"] == mod}
        want = flagged(scores[mod], DEPLOYED[mod])
        if have != want:
            sys.exit(f"{name}: {len(have ^ want)} reports disagree between "
                     f"tmp_merged2.csv and report_scores.csv at the deployed "
                     f"threshold of {DEPLOYED[mod]}")


def template(positives, mod):
    """A typical positive report of this modality, copied for added reports."""
    rows = [r for r in positives if r["t1.order_type_id"] == mod]
    if not rows:
        sys.exit(f"No positive report of order type {mod} to use as a template")
    usual = Counter(r["system_ifi_classification"] for r in rows).most_common(1)[0][0]
    return next(r for r in rows if r["system_ifi_classification"] == usual)


def apply_thresholds(positives, scores, orders, thresholds):
    """Positive tests as they would be at the given thresholds."""
    out = positives
    for mod, threshold in thresholds.items():
        old = {r["t1.test_id"] for r in positives if r["t1.order_type_id"] == mod}
        new = flagged(scores[mod], threshold)
        out = [r for r in out
               if r["t1.order_type_id"] != mod or r["t1.test_id"] in new]
        if new - old:
            base = template(positives, mod)
        for tid in sorted(new - old):
            if tid not in orders:
                sys.exit(f"Report {tid} is missing from all_db_tests.csv")
            patient, date = orders[tid]
            out = out + [dict(base, **{
                "t1.test_id": tid, "t1.patient_id": patient,
                "t1.collection_date": date, "t1.encounter_id": "",
                "t1.order_id": "", "t7.order_name": ""})]
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True,
                    help="directory of input CSVs, including report_scores.csv")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    data, out = Path(args.data).resolve(), Path(args.outdir).resolve()
    work = out / "thresholds"

    combine, ev = load_combine_tests(), load_evaluate()
    tmap, order_names = load_test_type_map(data)

    def load_gold():
        return ev.date_filter(
            ev.read_dict("patient_id", str(data / "gold_standard.csv")),
            "%d/%m/%Y")

    n_gold = sum(len(v) for v in load_gold().values())
    positives, cols = read_csv(data / "tmp_merged2.csv")
    orders = {r["test_id"]: (r["patient_id"], r["test_date"])
              for r in read_csv(data / "all_db_tests.csv")[0]}
    scores = load_scores(data / "report_scores.csv")
    check_deployed(positives, scores)

    rows = []
    for group, ct, pet in SETTINGS:
        key = f"ct{ct:.2f}_pet{pet:.2f}"
        print(f"  CT {ct:.2f}, PET {pet:.2f} ...", flush=True)
        src = work / key / "input"
        src.mkdir(parents=True, exist_ok=True)
        with open(src / "tmp_merged2.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(apply_thresholds(positives, scores, orders,
                                         {CT: ct, PET: pet}))
        shutil.copy(data / "all_db_tests.csv", src / "all_db_tests.csv")
        r = run_condition(key, [], src, work, combine, ev, tmap, order_names,
                          load_gold)
        det = r["tp"] + r["fp"]
        r.update(group=group, ct_threshold=round(ct, 2), pet_threshold=round(pet, 2),
                 sensitivity=100.0 * r["tp"] / n_gold if n_gold else 0.0,
                 precision=100.0 * r["tp"] / det if det else 0.0,
                 f1=2.0 * r["tp"] / (det + n_gold) if det + n_gold else 0.0)
        for mod, name, t in ((CT, "ct", ct), (PET, "pet", pet)):
            n = sum(p > t for _, p in scores[mod])
            r[f"{name}_flagged"] = n
            r[f"{name}_flagged_pct"] = (100.0 * n / len(scores[mod])
                                        if scores[mod] else 0.0)
        rows.append(r)

    print(f"\n{'CT':>5}{'PET':>6}{'CT flagged':>12}{'PET flagged':>13}"
          f"{'Episodes':>10}{'TP':>5}{'FN':>5}{'FP':>5}{'Sens %':>9}"
          f"{'Prec %':>9}{'F1':>9}")
    group = None
    for r in rows:
        if r["group"] != group:
            group = r["group"]
            print(f"  -- {group}")
        print(f"{r['ct_threshold']:>5.2f}{r['pet_threshold']:>6.2f}"
              f"{r['ct_flagged_pct']:>11.1f}%{r['pet_flagged_pct']:>12.1f}%"
              f"{r['episodes']:>10}{r['tp']:>5}{r['fn']:>5}{r['fp']:>5}"
              f"{r['sensitivity']:>9.2f}{r['precision']:>9.2f}{r['f1']:>9.4f}")

    fields = ["group", "ct_threshold", "pet_threshold", "ct_flagged",
              "ct_flagged_pct", "pet_flagged", "pet_flagged_pct", "episodes",
              "tp", "fn", "fp", "sensitivity", "precision", "f1"]
    path = out / "threshold_sensitivity.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
