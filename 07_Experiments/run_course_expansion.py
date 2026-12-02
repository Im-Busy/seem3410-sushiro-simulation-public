"""Run the patience sensitivity, safeguard factorial, and queue-trajectory experiments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time

from run_study import MODEL, HERE, clean_json, cohort_ids, config_for, digest, input_fingerprint, write_csv
from expansion_model import PATIENCE_STREAM, QueueBinSimulator, with_small_party_patience
from expansion_analysis import METRICS, factorial_effects, nominal_workload, normal_interval, pareto_members
import numpy as np

from src.generators import generate_replication_inputs
from src.simulator import SushiroSimulator


ORIGINAL = {
    "Reference": "FCFS_COMPAT",
    "A": "BOOTH_VARIANT_A",
    "B": "BOOTH_VARIANT_B",
    "Safeguard": "BOOTH_SAFEGUARD_FAIRNESS",
}
BASE, S8 = "Base", "S8_ABANDONMENT"


def factorial_design(base_cfg, settings):
    b0, b1 = settings["bypass_limits"]
    t0, t1 = settings["eligible_wait_min"]
    if not (0 <= b0 < b1 and 0 <= t0 < t1):
        raise ValueError("E2 requires ascending, nonnegative factor levels")
    original = (base_cfg.safeguard_max_bypasses, base_cfg.safeguard_wait_min)
    levels = [(b0, t0), (b1, t0), (b0, t1), (b1, t1)]
    if original not in levels:
        raise ValueError("The E2 grid must include the original safeguard")
    return {f"SG_{b}_{t}" if (b, t) != original else "Safeguard": (b, t) for b, t in levels}


def small_metrics(out):
    small = out.class_outcome_counts["SIZE_1_2"]
    n = small["cohort_parties"]
    return dict(
        small_eligible=n, small_seated_by_drain=small["seated_drain"],
        small_admin_expired=small["expired_drain"], small_abandoned=small["withdrawn_drain"],
        small_unfinished=small["unfinished_drain"],
        small_seated_by_drain_pct=100 * small["seated_drain"] / n if n else None,
        small_abandoned_pct=100 * small["withdrawn_drain"] / n if n else None,
    )


def run_matched_chunk(task):
    env, settings, seed, rep_ids, verify_replay = task
    base_cfg = config_for(env, ORIGINAL["Reference"])
    design = factorial_design(base_cfg, settings["e2"])
    cases = dict(ORIGINAL)
    cases.update(dict.fromkeys(design, ORIGINAL["Safeguard"]))
    s8_env = dict(env, scenario_id=settings["s8"]["scenario_id"])
    bin_min = settings["e3"]["queue_bin_min"]
    metrics, queues, replays = [], [], []
    for rep in rep_ids:
        parties, initial, cleaners = generate_replication_inputs(base_cfg, rep, seed)
        expected = cohort_ids(parties, base_cfg)
        cohort_sha = hashlib.sha256(json.dumps(expected).encode()).hexdigest()
        base_sha = input_fingerprint(parties, initial, cleaners)
        patience_parties = with_small_party_patience(
            parties, set(expected), mean_min=settings["s8"]["mean_patience_min"], seed=seed, rep_id=rep,
        )
        patience_sha = input_fingerprint(patience_parties, initial, cleaners)
        without_patience = [replace(p, withdrawal_time=None) if p.withdrawal_time is not None
                            else p for p in patience_parties]
        if input_fingerprint(without_patience, initial, cleaners) != base_sha:
            raise AssertionError("Patience changed exogenous inputs other than withdrawal deadlines")
        for environment, case_ids, case_env, tape, tape_sha in (
            (BASE, cases, env, parties, base_sha),
            (S8, ORIGINAL, s8_env, patience_parties, patience_sha),
        ):
            for name, policy in case_ids.items():
                cfg = config_for(case_env, policy)
                if environment == BASE and name in design:
                    b, t = design[name]
                    cfg = replace(cfg, safeguard_max_bypasses=b, safeguard_wait_min=t)
                args = (cfg, tape, initial, cleaners, rep, seed)
                with_bins = environment == BASE and name in ORIGINAL
                sim = QueueBinSimulator(*args, queue_bin_min=bin_min) if with_bins else SushiroSimulator(*args)
                out = sim.run()
                if (not out.party_conservation_ok or not out.seat_minute_conservation_ok
                        or out.eval_cohort_parties != len(expected)
                        or input_fingerprint(tape, initial, cleaners) != tape_sha):
                    raise AssertionError((environment, name, rep, "conservation, cohort or input tape"))
                small = small_metrics(out)
                if (out.withdrawn_parties_count != small["small_abandoned"]
                        or (environment == BASE and out.withdrawn_parties_count != 0)):
                    raise AssertionError((environment, name, rep, "abandonment cohort boundary"))
                metrics.append(clean_json(dict(
                    environment=environment, policy=name, rep_id=rep, base_input_sha256=base_sha,
                    input_sha256=tape_sha, cohort_sha256=cohort_sha, eval_cohort_parties=len(expected),
                    persons_served_close=out.persons_served_close,
                    mean_wait_size_1_2_min=out.mean_wait_size_1_2_min,
                    mean_wait_size_3_4_min=out.mean_wait_size_3_4_min,
                    mean_wait_checkin_min=out.mean_wait_checkin_min,
                    time_avg_active_queue_len=out.time_avg_active_queue_len,
                    **small,
                )))
                if with_bins:
                    if not math.isclose(sum(sim.queue_bin_areas), sim.active_queue_area_min,
                                        rel_tol=1e-10, abs_tol=1e-8):
                        raise AssertionError("Queue bins do not partition the base queue area")
                    queues.extend(dict(policy=name, rep_id=rep, start_min=i * bin_min,
                                       end_min=(i + 1) * bin_min, active_parties=area / bin_min)
                                  for i, area in enumerate(sim.queue_bin_areas))
                    if verify_replay:
                        row = clean_json(asdict(out))
                        del row["trace_events"]
                        replays.append(dict(row, input_sha256=tape_sha, cohort_sha256=cohort_sha))
    return metrics, queues, replays


def analyze(metrics, queues, design):
    by_cell = {}
    for row in metrics:
        cell = by_cell.setdefault((row["environment"], row["policy"]), {})
        if row["rep_id"] in cell:
            raise AssertionError("Duplicate replication in a cell")
        cell[row["rep_id"]] = row
    reference = by_cell[(BASE, "Reference")]
    reps = sorted(reference)
    if any(set(c) != set(reps) for c in by_cell.values()):
        raise AssertionError("Unmatched replication IDs")
    for (env, _), cell in by_cell.items():
        anchor = by_cell[(env, "Reference")]
        for r in reps:
            if (cell[r]["input_sha256"] != anchor[r]["input_sha256"]
                    or cell[r]["base_input_sha256"] != reference[r]["input_sha256"]
                    or cell[r]["cohort_sha256"] != reference[r]["cohort_sha256"]):
                raise AssertionError("CRN input or cohort fingerprint mismatch")

    summaries = []
    for (environment, policy), rows in by_cell.items():
        for metric in METRICS:
            summaries.append(dict(environment=environment, policy=policy, metric=metric,
                                  **normal_interval([rows[r][metric] for r in reps])))

    contrasts = []

    def compare(analysis, label, terms, targets):
        for metric in targets:
            values = []
            for r in reps:
                terms_r = [(sign, by_cell[key][r][metric]) for key, sign in terms]
                if all(x is not None for _, x in terms_r):
                    values.append(sum(sign * x for sign, x in terms_r))
            contrasts.append(dict(analysis=analysis, contrast=label, metric=metric,
                                  **normal_interval(values)))

    for environment in (BASE, S8):
        candidates = [name for e, name in by_cell if e == environment and name != "Reference"]
        for name, baseline in [(name, "Reference") for name in candidates] + [("A", "B")]:
            compare(environment, f"{name} - {baseline}",
                    [((environment, name), 1), ((environment, baseline), -1)],
                    METRICS if environment == S8 else METRICS[:-1])
    for name in ORIGINAL:
        compare("S8 - Base", name, [((S8, name), 1), ((BASE, name), -1)], METRICS)
    for name, other in (("A", "Reference"), ("B", "Reference"), ("A", "B")):
        compare("Change in policy gap", f"{name} - {other}",
                [((S8, name), 1), ((S8, other), -1),
                 ((BASE, name), -1), ((BASE, other), 1)], METRICS)

    effects = []
    for metric in METRICS[:4]:
        cells = [by_cell[(BASE, name)] for name in design]
        by_effect = {}
        for r in reps:
            values = [cell[r][metric] for cell in cells]
            if all(v is not None for v in values):
                for effect, value in factorial_effects(*values).items():
                    by_effect.setdefault(effect, []).append(value)
        for effect, values in by_effect.items():
            effects.append(dict(metric=metric, effect=effect, **normal_interval(values)))

    base_means = {(row["policy"], row["metric"]): row["mean"]
                  for row in summaries if row["environment"] == BASE}
    points = {name: (base_means[(name, METRICS[1])], base_means[(name, METRICS[0])])
              for e, name in by_cell if e == BASE}
    frontier = pareto_members(points)
    pareto = [dict(policy=name, small_wait_min=w, people_seated=people, on_frontier=name in frontier)
              for name, (w, people) in points.items()]

    bins = {}
    for row in queues:
        key = (row["policy"], row["start_min"], row["end_min"])
        bins.setdefault(key, []).append(row["active_parties"])
    trajectory = [dict(policy=name, start_min=start, end_min=end, **normal_interval(values))
                  for (name, start, end), values in bins.items()]
    return summaries, contrasts, effects, pareto, trajectory


def baseline_hashes(accepted):
    """Verify saved baseline outputs, simulator sources, and config checksums."""
    hashes = {}
    plan = accepted / "production_plan.json"
    config = MODEL / "configs" / "scenarios.json"
    expected = {config: json.loads(plan.read_text(encoding="utf-8"))["config_sha256"]}
    for phase in ("pilot", "production"):
        manifest = accepted / phase / "run_manifest.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        expected.update({manifest.parent / name: sha for name, sha in data["files"].items()})
        expected.update({MODEL / name: sha for name, sha in data["source_sha256"].items()})
        hashes[manifest.relative_to(accepted).as_posix()] = digest(manifest)
    hashes[plan.name] = digest(plan)
    for path, sha in expected.items():
        actual = digest(path)
        if actual != sha:
            raise AssertionError(f"Baseline hash mismatch: {path}")
        key = path.relative_to(accepted) if path.is_relative_to(accepted) else path.relative_to(MODEL)
        hashes[key.as_posix()] = actual
    return hashes


def check_replays(expected_dir, base_id, replays):
    def csv_value(value):
        if value is None:
            return ""
        return json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else str(value)

    first = replays[0]
    with (expected_dir / "production" / "replication_metrics.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames) != set(first):
            raise AssertionError("Replay and accepted output schemas differ")
        expected = {(row["policy_id"], int(row["rep_id"])): row
                    for row in reader if row["scenario_id"] == base_id}
    for row in replays:
        key = row["policy_id"], row["rep_id"]
        for field, value in row.items():
            if csv_value(value) != expected[key][field]:
                raise AssertionError(f"Accepted replay differs: {key}, {field}")
    return len(first)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="A new output directory")
    parser.add_argument("--accepted", type=Path, help="Optional saved baseline for read-only replay checks")
    parser.add_argument("--replications", type=int, help="Use a smaller count for a smoke run")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    output = args.output.resolve()
    accepted = args.accepted.resolve() if args.accepted else None
    if output.exists() or output.is_relative_to((HERE / "results" / "accepted").resolve()) or (
        accepted is not None and output.is_relative_to(accepted)
    ):
        parser.error("Output must be new and outside the accepted results")

    source_path = MODEL / "configs" / "scenarios.json"
    settings_path = MODEL / "course_expansion.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    env = next(e for e in source["environments"] if e["scenario_id"] == settings["base_environment"])
    if settings["s8"]["scenario_id"] != S8 or source["policies"] != list(ORIGINAL.values()):
        raise ValueError("Unexpected S8 ID or original policy order")
    selected = settings["replications"] if args.replications is None else args.replications
    if not 2 <= selected <= settings["replications"] or not 1 <= args.workers <= 16:
        parser.error("Replications must be 2 to the fixed design count; workers must be 1 to 16")
    start = time.perf_counter()
    source_hashes = {p.name: digest(p) for p in (
        Path(__file__), HERE / "run_study.py", HERE / "expansion_analysis.py", MODEL / "expansion_model.py",
        source_path, settings_path,
    )}
    source_hashes.update({f"src/{p.name}": digest(p) for p in sorted((MODEL / "src").glob("*.py"))})
    before = baseline_hashes(accepted) if accepted else None
    seed = source["master_seed"]
    first = settings["first_replication"]
    reps = list(range(first, first + selected))
    cfg = config_for(env, ORIGINAL["Reference"])
    design = factorial_design(cfg, settings["e2"])
    workload = nominal_workload(cfg)
    chunk_size = max(1, math.ceil(selected / (2 * args.workers)))
    tasks = [(env, settings, seed, reps[i:i + chunk_size], accepted is not None)
             for i in range(0, selected, chunk_size)]
    metrics, queues, replays = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (chunk_metrics, chunk_queues, chunk_replays) in enumerate(
                pool.map(run_matched_chunk, tasks), start=1):
            metrics.extend(chunk_metrics)
            queues.extend(chunk_queues)
            replays.extend(chunk_replays)
            print(f"Completed matched batch {i}/{len(tasks)} ({len(metrics)} policy runs)", flush=True)
    expected_runs = selected * (len(ORIGINAL) + len(ORIGINAL.keys() | design.keys()))
    if len(metrics) != expected_runs or (accepted and len(replays) != selected * len(ORIGINAL)):
        raise AssertionError("Unexpected run count")
    replay_fields = check_replays(accepted, env["scenario_id"], replays) if accepted else None
    if accepted and baseline_hashes(accepted) != before:
        raise AssertionError("Accepted baseline changed during the run")
    summaries, contrasts, effects, pareto, trajectory = analyze(metrics, queues, design)
    tables = {
        "e1_nominal_workload.csv": workload,
        "replication_metrics.csv": metrics,
        "cell_means.csv": summaries,
        "paired_contrasts.csv": contrasts,
        "e2_factorial_effects.csv": effects,
        "e3_pareto_points.csv": pareto,
        "e3_queue_replication_bins.csv": queues,
        "e3_queue_trajectory.csv": trajectory,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".course-expansion-", dir=output.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        for filename, rows in tables.items():
            write_csv(staging / filename, rows)
        manifest = dict(
            version=1, study_type="synthetic_simulation",
            master_seed=seed, replication_ids=reps, runs=len(metrics),
            design=settings, factorial_cells=design, original_policies=ORIGINAL,
            patience_stream=PATIENCE_STREAM, python=platform.python_version(), numpy=np.__version__,
            window_min=cfg.horizon_close_min, follow_up_min=cfg.horizon_drain_min,
            ci="normal 95% intervals across independent replications",
            baseline_replay_rows=len(replays), baseline_replay_fields=replay_fields,
            verified_baseline_hashes=before, source_sha256=source_hashes,
            output_sha256={name: digest(staging / name) for name in tables},
            elapsed_seconds=round(time.perf_counter() - start, 3),
        )
        (staging / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        staging.rename(output)
    print(f"Wrote {len(metrics)} policy runs to {output}; matched {len(replays)} accepted Base rows.")


if __name__ == "__main__":
    main()
