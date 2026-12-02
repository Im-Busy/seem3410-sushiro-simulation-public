"""Verify summary statistics and conservation checks for expansion CSV outputs."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def audit(root):
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    expected_reps = set(manifest["replication_ids"])
    design = manifest["factorial_cells"]
    base, sensitivity = "Base", "S8_ABANDONMENT"
    original = set(manifest["original_policies"])
    policy_sets = {base: original | set(design), sensitivity: original}

    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    def table(name):
        with (root / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def interval(row, values):
        finite = [x for x in values if math.isfinite(x)]
        n = len(finite)
        require(int(row["n"]) == n, row)
        avg = float(np.mean(finite)) if n else None
        se = float(np.std(finite, ddof=1)) / math.sqrt(n) if n > 1 else None
        hw = 1.96 * se if se is not None else None
        fields = {"mean": avg, "se": se, "half_width": hw,
                  "ci95_low": avg - hw if hw is not None else None,
                  "ci95_high": avg + hw if hw is not None else None}
        for key, expected in fields.items():
            require(row[key] == "" if expected is None else (
                row[key] != "" and math.isclose(float(row[key]), expected, rel_tol=1e-12, abs_tol=1e-10)
            ), (key, row, expected))

    for name, digest in manifest["output_sha256"].items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name)

    raw, per_rep = {}, defaultdict(list)
    for row in table("replication_metrics.csv"):
        e, p, r = row["environment"], row["policy"], int(row["rep_id"])
        require(p in policy_sets[e] and r in expected_reps and (e, p, r) not in raw, (e, p, r))
        raw[e, p, r] = row
        per_rep[r].append(row)
        n, seat, abandon, expired, unfinished = (int(row[k]) for k in (
            "small_eligible", "small_seated_by_drain", "small_abandoned",
            "small_admin_expired", "small_unfinished",
        ))
        require(n == seat + abandon + expired + unfinished and min(seat, abandon, expired, unfinished) >= 0,
                "Small-party partition")
        require(e == sensitivity or abandon == 0, "Base has withdrawal")
        for metric, count in (("small_seated_by_drain_pct", seat), ("small_abandoned_pct", abandon)):
            require(math.isclose(float(row[metric]), 100 * count / n) if n else row[metric] == "", metric)
    expected_runs = sum(map(len, policy_sets.values())) * len(expected_reps)
    require(len(raw) == manifest["runs"] == expected_runs, "Incorrect replication grid")
    require(len({raw[base, "Reference", r]["input_sha256"] for r in expected_reps}) == len(expected_reps),
            "Duplicate Base tape across replication sets")
    for r, rows in per_rep.items():
        for k in ("base_input_sha256", "cohort_sha256", "eval_cohort_parties", "small_eligible"):
            require(len({row[k] for row in rows}) == 1, (r, k))
        for env in policy_sets:
            require(len({row["input_sha256"] for row in rows if row["environment"] == env}) == 1,
                    (r, env, "Unmatched CRN input"))
        anchor = raw[base, "Reference", r]
        require(anchor["base_input_sha256"] == anchor["input_sha256"], (r, "Base linkage"))
        if int(anchor["small_eligible"]):
            require(raw[sensitivity, "Reference", r]["input_sha256"] != anchor["input_sha256"],
                    (r, "No patience fingerprint difference"))

    def seq(e, p, metric):
        return np.array([float(raw[e, p, r][metric] or "nan") for r in sorted(expected_reps)])

    means = table("cell_means.csv")
    for row in means:
        interval(row, seq(row["environment"], row["policy"], row["metric"]))

    paired = table("paired_contrasts.csv")
    for row in paired:
        group, label, metric = row["analysis"], row["contrast"], row["metric"]
        first, _, second = label.partition(" - ")
        if group in policy_sets:
            values = seq(group, first, metric) - seq(group, second, metric)
        elif group == "S8 - Base":
            values = seq(sensitivity, first, metric) - seq(base, first, metric)
        elif group == "Change in policy gap":
            values = ((seq(sensitivity, first, metric) - seq(sensitivity, second, metric))
                      - (seq(base, first, metric) - seq(base, second, metric)))
        else:
            raise AssertionError(f"Unknown analysis: {group}")
        interval(row, values)

    effects = table("e2_factorial_effects.csv")
    require(len(effects) == 12, "Expected three contrasts for each of four metrics")
    for row in effects:
        by_levels = {tuple(levels): seq(base, p, row["metric"]) for p, levels in design.items()}
        b_lo, b_hi = sorted({b for b, _ in by_levels})
        w_lo, w_hi = sorted({w for _, w in by_levels})
        contrasts = {
            "bypass_high_minus_low": lambda b, w: 1 if b == b_hi else -1,
            "wait_high_minus_low": lambda b, w: 1 if w == w_hi else -1,
            "bypass_by_wait": lambda b, w: 1 if (b == b_hi) == (w == w_hi) else -1,
        }
        codes = contrasts[row["effect"]]
        interval(row, sum(codes(*levels) * values for levels, values in by_levels.items()) / 2)

    points = table("e3_pareto_points.csv")
    require({p["policy"] for p in points} == policy_sets[base], "Incomplete Pareto set")
    for row in points:
        x, y = float(row["small_wait_min"]), float(row["people_seated"])
        require(math.isclose(x, np.nanmean(seq(base, row["policy"], "mean_wait_size_1_2_min")))
                and math.isclose(y, np.mean(seq(base, row["policy"], "persons_served_close"))),
                "Pareto coordinates differ from raw rows")
        better = [(float(p["small_wait_min"]), float(p["people_seated"])) for p in points]
        strict = any(w <= x and s >= y and (w, s) != (x, y) for w, s in better)
        require(row["on_frontier"] == str(not strict), row)

    bin_rows = table("e3_queue_replication_bins.csv")
    bin_min = manifest["design"]["e3"]["queue_bin_min"]
    holds, bins = defaultdict(dict), defaultdict(dict)
    for row in bin_rows:
        p, r, t = row["policy"], int(row["rep_id"]), int(row["start_min"])
        x = float(row["active_parties"])
        require(p in original and r in expected_reps and t not in holds[p, r] and 0 <= x
                and int(row["end_min"]) - t == bin_min, row)
        holds[p, r][t] = bins[p, t][r] = x
    all_bins = set(range(0, int(manifest["window_min"]), bin_min))
    for p in original:
        for r in expected_reps:
            require(set(holds[p, r]) == all_bins, (p, r, "Missing queue bins"))
            require(math.isclose(float(raw[base, p, r]["time_avg_active_queue_len"]),
                                 np.mean(list(holds[p, r].values())), abs_tol=1e-10), (p, r, "Queue area"))
    trajectory = table("e3_queue_trajectory.csv")
    require(len(trajectory) == len(original) * len(all_bins), "Incorrect queue trajectory count")
    for row in trajectory:
        interval(row, list(bins[row["policy"], int(row["start_min"])].values()))
    print(f"PASS: {len(raw)} raw rows, {len(means)} cell means, {len(paired)} paired intervals, "
          f"{len(effects)} factorial effects, {len(points)} Pareto points, {len(bin_rows)} queue bins")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    audit(parser.parse_args().results)
