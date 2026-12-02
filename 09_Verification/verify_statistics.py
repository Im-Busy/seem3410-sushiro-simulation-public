"""Verify CSV statistics and conservation checks for baseline study outputs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from scipy.stats import t


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.results
    rows = read(root / "replication_metrics.csv")
    summaries = read(root / "summary_metrics.csv")
    contrasts = read(root / "paired_contrasts.csv")
    raw_d = read(root / "paired_differences.csv")
    fingerprints = read(root / "input_fingerprints.csv")
    manifest = json.loads((root / "run_manifest.json").read_text())
    checks, errors = 0, []

    def check(ok, name):
        nonlocal checks
        checks += 1
        if not ok:
            errors.append(name)

    def equal(x, y):
        return math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-8)

    def calc(values):
        n = len(values)
        if n == 0:
            return dict(n=0, mean=None, sd=None, se=None, half_width=None,
                        ci95_low=None, ci95_high=None)
        mean = statistics.mean(values)
        if n == 1:
            return dict(n=1, mean=mean, sd=None, se=None, half_width=None,
                        ci95_low=None, ci95_high=None)
        sd = statistics.stdev(values)
        se = sd / math.sqrt(n)
        hw = float(t.ppf(.975, n - 1)) * se
        return dict(n=n, mean=mean, sd=sd, se=se, half_width=hw,
                    ci95_low=mean - hw, ci95_high=mean + hw)

    def audit_stats(record, values, prefix, label):
        for name, expected in calc(values).items():
            got = record[prefix + name]
            check(got == "" if expected is None else got != "" and equal(got, expected),
                  (label, name, got, expected))

    by_cell, unique = {}, set()
    fp_map = {(r["scenario_id"], r["rep_id"]): r for r in fingerprints}
    for row in rows:
        key = (row["scenario_id"], row["policy_id"], row["rep_id"])
        check(key not in unique, ("duplicate replication", key))
        unique.add(key)
        by_cell.setdefault(key[:2], {})[key[2]] = row
        ref = fp_map[(key[0], key[2])]
        check(row["input_sha256"] == ref["input_sha256"], ("input match", key))
        check(row["cohort_sha256"] == ref["cohort_sha256"], ("cohort match", key))
        check(int(row["eval_cohort_parties"]) == int(ref["cohort_count"]), ("cohort count", key))
        area_fields = ["occupied_person_seat_min", "occupied_spare_seat_min",
                       "offered_seat_min", "dirty_waiting_seat_min", "cleaning_seat_min",
                       "held_idle_seat_min", "ready_idle_seat_min"]
        check(equal(sum(float(row[m]) for m in area_fields), row["total_seat_minutes_window"]),
              ("seat areas", key))
        check(all(float(row[m]) >= -1e-9 for m in area_fields), ("nonnegative area", key))
        check(row["party_conservation_ok"] == "True" and row["seat_minute_conservation_ok"] == "True",
              ("runtime invariants", key))
        groups = json.loads(row["class_outcome_counts"])
        for name in groups["ALL"]:
            check(groups["ALL"][name] == sum(groups[g][name] for g in
                  ("SIZE_1_2", "SIZE_3_4", "SIZE_5_6", "SIZE_7_12")), ("size partition", key, name))
            check(groups["ALL"][name] == sum(groups[g][name] for g in
                  ("CHANNEL_WALK_IN", "CHANNEL_RESERVATION")), ("channel partition", key, name))
        for name in ("status_counts_at_close", "status_counts_at_drain"):
            check(sum(json.loads(row[name]).values()) == int(row["total_generated_parties"]),
                  ("status conservation", key, name))
    for row in summaries:
        key = (row["scenario_id"], row["policy_id"])
        replicates = by_cell[key]
        check(len(replicates) == manifest["replications_per_cell"], ("replication count", key))
        for name in row:
            if not name.endswith("_mean"):
                continue
            metric = name[:-5]
            vals = [float(r[metric]) for r in replicates.values()
                    if r[metric] != "" and math.isfinite(float(r[metric]))]
            audit_stats(row, vals, metric + "_", (key, metric))

    raw_group = {}
    for row in raw_d:
        key = (row["scenario_id"], row["proposal_policy"], row["baseline_policy"], row["metric"])
        raw_group.setdefault(key, []).append(row)
        proposed = by_cell[key[:2]][row["rep_id"]]
        baseline = by_cell[(key[0], key[2])][row["rep_id"]]
        check(equal(row["proposal"], proposed[key[3]]) and equal(row["baseline"], baseline[key[3]]),
              ("raw contrast inputs", key, row["rep_id"]))
        check(equal(row["difference"], float(row["proposal"]) - float(row["baseline"])),
              ("raw paired difference", key, row["rep_id"]))
    for row in contrasts:
        key = (row["scenario_id"], row["proposal_policy"], row["baseline_policy"], row["metric"])
        pair_rows = raw_group.get(key, [])
        check(len({p["rep_id"] for p in pair_rows}) == len(pair_rows), ("duplicate pair", key))
        audit_stats(row, [float(p["difference"]) for p in pair_rows], "diff_", key)
        for label, field in (("baseline_mean", "baseline"), ("proposal_mean", "proposal")):
            expected = statistics.mean(float(r[field]) for r in pair_rows) if pair_rows else None
            check(row[label] == "" if expected is None else equal(row[label], expected),
                  ("contrast mean", key, label))
    for name, expected in manifest["files"].items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        check(actual == expected, ("manifest file hash", name))
    plan = json.loads((root.parent / "production_plan.json").read_text())
    pilot = json.loads((root.parent / "pilot/run_manifest.json").read_text())
    check(not (set(pilot["rep_ids"]) & set(manifest["rep_ids"])), "pilot production disjoint")
    check(pilot["master_seed"] == manifest["master_seed"] == 20261106, "master seed")
    check(plan["selected_replications"] == manifest["replications_per_cell"], "fixed production R")
    report = dict(status="PASS" if not errors else "FAIL", checks=checks,
                  failures=errors[:30], failed_count=len(errors), replications=len(rows),
                  summary_cells=len(summaries), paired_summary_rows=len(contrasts),
                  raw_paired_rows=len(raw_d))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
