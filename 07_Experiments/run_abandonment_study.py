"""Reproduce the matched abandonment-baseline study used in the rebuilt report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from run_study import HERE, MODEL, PROJECT, clean_json, cohort_ids, config_for, digest, input_fingerprint, write_csv
from expansion_model import PATIENCE_STREAM, with_small_party_patience
from src.generators import generate_replication_inputs
from src.simulator import SushiroSimulator

POLICIES = (
    ("Reference", "FCFS_COMPAT"),
    ("A", "BOOTH_VARIANT_A"),
    ("B", "BOOTH_VARIANT_B"),
    ("Safeguard", "BOOTH_SAFEGUARD_FAIRNESS"),
)
KEY_METRICS = (
    "persons_served_close",
    "mean_wait_checkin_min",
    "mean_wait_size_1_2_min",
    "mean_wait_size_3_4_min",
    "mean_wait_size_5_6_min",
    "all_cohort_elig_delay_min",
    "restricted_elig_delay_min",
    "occupied_spare_seat_min",
    "occupied_person_seat_min",
    "held_idle_seat_min",
    "unfinished_at_drain_count",
    "expired_parties_count",
    "withdrawn_parties_count",
    "small_seated_by_drain_pct",
    "small_abandoned_pct",
    "small_expired_pct",
    "small_unfinished_pct",
    "mean_bypasses_small_1_2",
)
BLOCK_SLOTS = (4, 8, 4)


def extra_small_metrics(out):
    small = out.class_outcome_counts["SIZE_1_2"]
    n = small["cohort_parties"]
    return {
        "small_eligible": n,
        "small_seated_by_drain": small["seated_drain"],
        "small_admin_expired": small["expired_drain"],
        "small_abandoned": small["withdrawn_drain"],
        "small_unfinished": small["unfinished_drain"],
        "small_seated_by_drain_pct": 100.0 * small["seated_drain"] / n if n else None,
        "small_abandoned_pct": 100.0 * small["withdrawn_drain"] / n if n else None,
        "small_expired_pct": 100.0 * small["expired_drain"] / n if n else None,
        "small_unfinished_pct": 100.0 * small["unfinished_drain"] / n if n else None,
    }


def run_chunk(task):
    env_label, env_dict, patience_mean, seed, rep_ids, policy_list = task
    base_cfg = config_for(env_dict, "FCFS_COMPAT")
    rows = []
    for rep in rep_ids:
        parties, initial, cleaners = generate_replication_inputs(base_cfg, rep, seed)
        expected = cohort_ids(parties, base_cfg)
        cohort_sha = hashlib.sha256(json.dumps(expected).encode()).hexdigest()
        base_sha = input_fingerprint(parties, initial, cleaners)
        if patience_mean is not None:
            tape = with_small_party_patience(
                parties, set(expected), mean_min=patience_mean, seed=seed, rep_id=rep
            )
            tape_sha = input_fingerprint(tape, initial, cleaners)
        else:
            tape = parties
            tape_sha = base_sha
        for pname, pid in policy_list:
            cfg = config_for(env_dict, pid)
            sim = SushiroSimulator(cfg, tape, initial, cleaners, rep, seed)
            out = sim.run()
            if (
                not out.party_conservation_ok
                or not out.seat_minute_conservation_ok
                or out.eval_cohort_parties != len(expected)
                or input_fingerprint(tape, initial, cleaners) != tape_sha
            ):
                raise AssertionError((env_label, pname, rep, "invariant failed"))
            sm = extra_small_metrics(out)
            row = {
                "scenario": env_label,
                "policy": pname,
                "policy_id": pid,
                "rep_id": rep,
                "patience_mean_min": patience_mean if patience_mean is not None else "none",
                "base_input_sha256": base_sha,
                "input_sha256": tape_sha,
                "cohort_sha256": cohort_sha,
                "eval_cohort_parties": len(expected),
                "effective_cleaners": out.effective_cleaners,
                "persons_served_close": out.persons_served_close,
                "parties_seated_close": out.parties_seated_close,
                "persons_served_drain": out.persons_served_drain,
                "parties_seated_drain": out.parties_seated_drain,
                "mean_wait_checkin_min": out.mean_wait_checkin_min,
                "mean_wait_size_1_2_min": out.mean_wait_size_1_2_min,
                "mean_wait_size_3_4_min": out.mean_wait_size_3_4_min,
                "mean_wait_size_5_6_min": out.mean_wait_size_5_6_min,
                "all_cohort_elig_delay_min": out.all_cohort_elig_delay_min,
                "restricted_elig_delay_min": out.restricted_elig_delay_min,
                "occupied_spare_seat_min": out.occupied_spare_seat_min,
                "occupied_person_seat_min": out.occupied_person_seat_min,
                "held_idle_seat_min": out.held_idle_seat_min,
                "booth_spare_ratio_when_occupied": out.booth_spare_ratio_when_occupied,
                "unfinished_at_close_count": out.unfinished_at_close_count,
                "unfinished_at_drain_count": out.unfinished_at_drain_count,
                "seated_in_service_at_drain_count": out.seated_in_service_at_drain_count,
                "expired_parties_count": out.expired_parties_count,
                "withdrawn_parties_count": out.withdrawn_parties_count,
                "noshow_parties_count": out.noshow_parties_count,
                "mean_bypasses_small_1_2": out.mean_bypasses_small_1_2,
                **sm,
            }
            rows.append(clean_json(row))
    return rows


def student_t_summary(values):
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return dict(n=0, mean=None, sd=None, se=None, half_width_t=None, ci95_low_t=None, ci95_high_t=None,
                    half_width_z=None, ci95_low_z=None, ci95_high_z=None)
    mean = float(np.mean(vals))
    if n == 1:
        return dict(n=1, mean=mean, sd=0.0, se=0.0, half_width_t=0.0, ci95_low_t=mean, ci95_high_t=mean,
                    half_width_z=0.0, ci95_low_z=mean, ci95_high_z=mean)
    sd = float(np.std(vals, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    hw_t = t_crit * se
    hw_z = 1.96 * se
    return dict(
        n=n, mean=mean, sd=sd, se=se,
        half_width_t=hw_t, ci95_low_t=mean - hw_t, ci95_high_t=mean + hw_t,
        half_width_z=hw_z, ci95_low_z=mean - hw_z, ci95_high_z=mean + hw_z,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    profile = (MODEL / "configs/sushi_booking_profile.json" if MODEL == PROJECT
               else HERE / "results/kaggle_sushi/booking_profile.json")
    parser.add_argument("--profile", type=Path, default=profile)
    parser.add_argument("--prior-s8", type=Path, help="Course-expansion replication_metrics.csv for replay checking")
    parser.add_argument("--replications", type=int, default=160, help="Use fewer sets for a diagnostic run")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = parser.parse_args()
    out_dir = args.output.resolve()
    if out_dir.exists():
        parser.error("Output must be a new directory")
    if not 2 <= args.replications <= 160 or not 1 <= args.workers <= 16:
        parser.error("Use 2-160 replications and 1-16 workers")
    t0 = time.perf_counter()
    config = MODEL / "configs/scenarios.json"
    settings_path = MODEL / "course_expansion.json"
    spec = json.loads(config.read_text(encoding="utf-8"))
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    booking_profile = json.loads(args.profile.read_text(encoding="utf-8"))
    seed = spec["master_seed"]
    first = spec["production_first_rep_id"]
    reps = list(range(first, first + args.replications))

    envs_by_id = {e["scenario_id"]: e for e in spec["environments"]}
    base_cfg = config_for(envs_by_id["ENV_SYNTH_BASE_V1"], "FCFS_COMPAT")
    base_bookings = sum(n * m for n, m in zip(BLOCK_SLOTS, base_cfg.reservation_Slot_means))
    total_b = booking_profile["selected_bookings"]
    for key, size in (("counts_by_block", len(BLOCK_SLOTS)), ("counts_by_size", 6)):
        counts = booking_profile[key]
        if total_b <= 0 or len(counts) != size or any(c < 0 for c in counts) or sum(counts) != total_b:
            parser.error(f"Inconsistent booking profile: {key}")
    booking_env = {
        "scenario_id": "KAGGLE_SUSHI_BOOKING_MIX",
        "overrides": {
            "reservation_Slot_means": [
                base_bookings * c / total_b / n for c, n in zip(booking_profile["counts_by_block"], BLOCK_SLOTS)
            ],
            "reservation_size_probs": [c / total_b for c in booking_profile["counts_by_size"]],
        },
    }

    # Scenarios to run with abandonment enabled (mean patience 90 min unless varied)
    scenario_specs = [
        ("BASE_ABANDON_90", envs_by_id["ENV_SYNTH_BASE_V1"], 90.0),
        ("SENS_DEMAND_PLUS20", envs_by_id["S1_HIGH_DEMAND_120"], 90.0),
        ("SENS_ONE_CLEANER", envs_by_id["S2_SINGLE_CLEANER"], 90.0),
        ("SENS_INCIDENTS_ABSENCE", envs_by_id["S3_INCIDENTS_AND_ABSENCE"], 90.0),
        ("SENS_LARGE_PARTIES_HOLDS", envs_by_id["S4_LARGE_PARTY_HOLDS"], 90.0),
        ("SENS_EMPTY_START", envs_by_id["S5_EMPTY_START"], 90.0),
        ("SENS_WALKIN_RELABEL", envs_by_id["S6_WALKIN_ONLY_FALLBACK"], 90.0),
        ("SENS_SIZE3_ENRICHED", envs_by_id["S7_SIZE3_ENRICHED_MIX"], 90.0),
        ("SENS_BOOKING_PROFILE", booking_env, 90.0),
        ("SENS_NO_ABANDONMENT", envs_by_id["ENV_SYNTH_BASE_V1"], None),
    ]

    chunk_size = min(20, max(1, len(reps) // args.workers))
    tasks = []
    for label, env_d, pmean in scenario_specs:
        for i in range(0, len(reps), chunk_size):
            tasks.append((label, env_d, pmean, seed, reps[i : i + chunk_size], POLICIES))

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, chunk_rows in enumerate(pool.map(run_chunk, tasks), start=1):
            all_rows.extend(chunk_rows)
            if idx % 16 == 0 or idx == len(tasks):
                print(f"Batch {idx}/{len(tasks)} done ({len(all_rows)} runs, {time.perf_counter()-t0:.1f}s)", flush=True)

    matched_ce = 0
    if args.prior_s8:
        with args.prior_s8.open(encoding="utf-8", newline="") as stream:
            saved_ce = {(row["policy"], int(row["rep_id"])): row for row in csv.DictReader(stream)
                        if row["environment"] == settings["s8"]["scenario_id"]}
        for row in all_rows:
            if row["scenario"] != "BASE_ABANDON_90":
                continue
            ref = saved_ce[row["policy"], row["rep_id"]]
            for field in ("base_input_sha256", "input_sha256", "cohort_sha256"):
                if row[field] != ref[field]:
                    raise AssertionError(f"S8 fingerprint mismatch: {row['policy']} {row['rep_id']} {field}")
            for field in ("persons_served_close", "mean_wait_size_1_2_min", "mean_wait_size_3_4_min",
                          "small_abandoned_pct", "small_seated_by_drain_pct"):
                observed = row[field]
                expected = ref[field]
                if observed is None and expected == "":
                    continue
                if observed is None or not expected or not math.isclose(
                    float(observed), float(expected), rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise AssertionError(f"S8 outcome mismatch: {row['policy']} {row['rep_id']} {field}")
            matched_ce += 1
        print(f"Matched {matched_ce} saved S8 runs.")

    # Compute summaries and paired contrasts
    by_cell = {}
    for r in all_rows:
        by_cell.setdefault((r["scenario"], r["policy"]), {})[r["rep_id"]] = r

    # Verify CRN fingerprints within every scenario
    for label, _, _ in scenario_specs:
        ref_cell = by_cell[(label, "Reference")]
        for pname, _ in POLICIES[1:]:
            cand = by_cell[(label, pname)]
            for rep in reps:
                if cand[rep]["input_sha256"] != ref_cell[rep]["input_sha256"] or cand[rep]["cohort_sha256"] != ref_cell[rep]["cohort_sha256"]:
                    raise AssertionError(f"CRN mismatch in {label} {pname} rep {rep}")

    cell_summary = []
    for label, _, _ in scenario_specs:
        for pname, _ in POLICIES:
            cell = by_cell[(label, pname)]
            for m in KEY_METRICS:
                s = student_t_summary([cell[r][m] for r in reps])
                cell_summary.append({"scenario": label, "policy": pname, "metric": m, **s})

    contrasts = []
    pairs = [("A", "Reference"), ("B", "Reference"), ("Safeguard", "Reference"), ("B", "A"), ("A", "B")]
    for label, _, _ in scenario_specs:
        for prop, base in pairs:
            c_p = by_cell[(label, prop)]
            c_b = by_cell[(label, base)]
            for m in KEY_METRICS:
                diffs = []
                for r in reps:
                    vp, vb = c_p[r][m], c_b[r][m]
                    if vp is not None and vb is not None:
                        diffs.append(float(vp) - float(vb))
                s = student_t_summary(diffs)
                contrasts.append({"scenario": label, "contrast": f"{prop} - {base}", "metric": m, **s})

    out_dir.mkdir(parents=True)
    write_csv(out_dir / "replication_metrics.csv", all_rows)
    write_csv(out_dir / "cell_summary.csv", cell_summary)
    write_csv(out_dir / "paired_contrasts.csv", contrasts)

    manifest = {
        "master_seed": seed,
        "replication_ids": [reps[0], reps[-1], len(reps)],
        "total_runs": len(all_rows),
        "scenarios": [
            dict(label=label, environment=environment, patience_mean_min=mean)
            for label, environment, mean in scenario_specs
        ],
        "source_sha256": {
            path.relative_to(PROJECT).as_posix(): digest(path)
            for path in (
                Path(__file__).resolve(),
                config, settings_path, MODEL / "expansion_model.py",
                Path(__file__).with_name("run_study.py").resolve(),
                *sorted((MODEL / "src").glob("*.py")),
            )
        },
        "booking_profile_sha256": digest(args.profile),
        "patience_stream": PATIENCE_STREAM,
        "verified_s8_match_runs": matched_ce,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "outputs_sha256": {
            name: digest(out_dir / name)
            for name in ("replication_metrics.csv", "cell_summary.csv", "paired_contrasts.csv")
        },
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {manifest['elapsed_seconds']}s -> {out_dir}")


if __name__ == "__main__":
    main()
