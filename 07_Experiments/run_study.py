"""Run the pilot sizing and production simulation batches for the baseline study."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, fields
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent if HERE.name == "07_Experiments" else HERE
MODEL = PROJECT / "06_Model" if (PROJECT / "06_Model" / "src").exists() else PROJECT
sys.path.insert(0, str(MODEL))

from src.generators import generate_replication_inputs
from src.schema import ScenarioConfig
from src.simulator import SushiroSimulator

CONTRASTS = (
    ("BOOTH_VARIANT_A", "FCFS_COMPAT"),
    ("BOOTH_VARIANT_B", "FCFS_COMPAT"),
    ("BOOTH_SAFEGUARD_FAIRNESS", "FCFS_COMPAT"),
    ("BOOTH_VARIANT_B", "BOOTH_VARIANT_A"),
    ("BOOTH_SAFEGUARD_FAIRNESS", "BOOTH_VARIANT_A"),
)
IDENTIFIERS = {"scenario_id", "policy_id", "rep_id", "master_seed", "trace_events"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_fingerprint(parties, initial, cleaners):
    payload = {"parties": [asdict(p) for p in parties],
               "initial": [(asdict(p), r, d) for p, r, d in initial],
               "effective_cleaners": cleaners}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mean_interval(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(values)
    if n == 0:
        return dict(n=0, mean=None, sd=None, se=None, half_width=None,
                    ci95_low=None, ci95_high=None)
    mean = math.fsum(values) / n
    if n < 2:
        return dict(n=n, mean=mean, sd=None, se=None, half_width=None,
                    ci95_low=None, ci95_high=None)
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    se = sd / math.sqrt(n)
    hw = float(student_t.ppf(0.975, n - 1)) * se
    return dict(n=n, mean=mean, sd=sd, se=se, half_width=hw,
                ci95_low=mean - hw, ci95_high=mean + hw)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list))
                         else v for k, v in row.items()} for row in rows)


def clean_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    return value


def cohort_ids(parties, cfg):
    result = []
    for party in parties:
        if party.is_initial_waiter or party.checkin_time is None or not 1 <= party.party_size <= 12:
            continue
        eligibility = max(party.checkin_time, party.slot_time or 0.0)
        if party.channel == "RESERVATION":
            cutoff = min((party.slot_time or 0) + cfg.noshow_grace_min, cfg.horizon_close_min)
            if party.checkin_time > cutoff:
                continue
        if 0 <= eligibility < cfg.horizon_close_min:
            result.append(party.party_id)
    return sorted(result)


def config_for(env, policy):
    valid = {f.name for f in fields(ScenarioConfig)}
    overrides = env.get("overrides", {})
    unknown = set(overrides) - valid
    if unknown:
        raise ValueError(f"Unknown config fields: {unknown}")
    return ScenarioConfig(scenario_id=env["scenario_id"], policy_id=policy,
                          description=env.get("description", ""), **overrides)


def environment_batch(task):
    spec, env, rep_ids = task
    rows, fingerprints = [], []
    scenario = env["scenario_id"]
    for rep_id in rep_ids:
        cfg = config_for(env, spec["policies"][0])
        parties, initial, cleaners = generate_replication_inputs(
            cfg, rep_id=rep_id, master_seed=spec["master_seed"])
        fingerprint = input_fingerprint(parties, initial, cleaners)
        expected_cohort = cohort_ids(parties, cfg)
        cohort_sha = hashlib.sha256(json.dumps(expected_cohort).encode()).hexdigest()
        fingerprints.append(dict(scenario_id=scenario, rep_id=rep_id,
                                 master_seed=spec["master_seed"],
                                 input_sha256=fingerprint,
                                 effective_cleaners=cleaners,
                                 cohort_count=len(expected_cohort),
                                 cohort_sha256=cohort_sha))
        for policy in spec["policies"]:
            sim = SushiroSimulator(config_for(env, policy), parties, initial,
                                   cleaners, rep_id=rep_id,
                                   master_seed=spec["master_seed"])
            out = clean_json(asdict(sim.run()))
            if not out["party_conservation_ok"] or not out["seat_minute_conservation_ok"]:
                raise AssertionError((scenario, policy, rep_id, "conservation"))
            if out["eval_cohort_parties"] != len(expected_cohort):
                raise AssertionError((scenario, policy, rep_id, "exogenous cohort"))
            if input_fingerprint(parties, initial, cleaners) != fingerprint:
                raise AssertionError("Simulator mutated shared input tape")
            out.pop("trace_events", None)
            out["input_sha256"] = fingerprint
            out["cohort_sha256"] = cohort_sha
            rows.append(out)
    return rows, fingerprints


def run_batch(spec, rep_ids, output, phase):
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows, fingerprints = [], []
    tasks = [(spec, env, list(rep_ids)) for env in spec["environments"]]
    workers = min(4, len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # map preserves configuration order, independently of process completion.
        for env, (env_rows, env_fingerprints) in zip(
                spec["environments"], pool.map(environment_batch, tasks)):
            rows.extend(env_rows)
            fingerprints.extend(env_fingerprints)
            scenario = env["scenario_id"]
            print(f"{phase}: {scenario}: {len(rep_ids)} matched replication sets", flush=True)
    write_csv(output / "replication_metrics.csv", rows)
    write_csv(output / "input_fingerprints.csv", fingerprints)
    configured = [tuple(pair) for pair in spec["precision_plan"]["primary_contrasts"]]
    summary, contrasts, differences = summarize(rows, tuple(dict.fromkeys(CONTRASTS + tuple(configured))))
    write_csv(output / "summary_metrics.csv", summary)
    write_csv(output / "paired_contrasts.csv", contrasts)
    write_csv(output / "paired_differences.csv", differences)
    sources = {f"src/{p.name}": digest(p) for p in sorted((MODEL / "src").glob("*.py"))}
    manifest = dict(
        schema_version=2, phase=phase, as_of="2026-11-05",
        timezone="Asia/Hong_Kong", study_type="synthetic_simulation",
        master_seed=spec["master_seed"], rep_ids=list(rep_ids),
        replications_per_cell=len(rep_ids), policies=spec["policies"],
        environments=[e["scenario_id"] for e in spec["environments"]],
        total_replication_runs=len(rows), source_sha256=sources,
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        all_party_conservation_passed=True, all_seat_minute_conservation_passed=True,
        elapsed_seconds=time.perf_counter() - start, local_worker_processes=workers,
        files={p.name: digest(p) for p in sorted(output.glob("*.csv"))},
        ci="paired Student t 95% intervals across independent replications",
    )
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rows, summary, contrasts, manifest


def summarize(rows, contrast_pairs=CONTRASTS):
    cells = {}
    for row in rows:
        key = (row["scenario_id"], row["policy_id"])
        cells.setdefault(key, {})[row["rep_id"]] = row
    numeric = [k for k, value in rows[0].items()
               if k not in IDENTIFIERS and not isinstance(value, (bool, str))
               and (value is None or isinstance(value, (int, float)))]
    summaries = []
    for (scenario, policy), replicates in cells.items():
        record = dict(scenario_id=scenario, policy_id=policy, replications=len(replicates))
        for metric in numeric:
            stats = mean_interval([r[metric] for r in replicates.values()])
            record.update({f"{metric}_{name}": value for name, value in stats.items()})
        summaries.append(record)
    contrasts, differences = [], []
    for scenario in dict.fromkeys(row["scenario_id"] for row in rows):
        for proposal, baseline in contrast_pairs:
            if (scenario, proposal) not in cells or (scenario, baseline) not in cells:
                continue
            proposed, reference = cells[(scenario, proposal)], cells[(scenario, baseline)]
            if set(proposed) != set(reference):
                raise AssertionError("Unmatched replication IDs")
            for rep_id in proposed:
                if proposed[rep_id]["input_sha256"] != reference[rep_id]["input_sha256"]:
                    raise AssertionError("Unmatched input fingerprints")
            for metric in numeric:
                valid = [(rep_id, proposed[rep_id][metric], reference[rep_id][metric])
                         for rep_id in sorted(proposed)
                         if proposed[rep_id][metric] is not None
                         and reference[rep_id][metric] is not None
                         and math.isfinite(float(proposed[rep_id][metric]))
                         and math.isfinite(float(reference[rep_id][metric]))]
                vals = [float(p) - float(b) for _, p, b in valid]
                stats = mean_interval(vals)
                refmean = mean_interval([b for _, _, b in valid])["mean"]
                propmean = mean_interval([p for _, p, _ in valid])["mean"]
                pct = (100 * stats["mean"] / refmean
                       if refmean is not None and refmean != 0 else None)
                record = dict(scenario_id=scenario, proposal_policy=proposal,
                              baseline_policy=baseline, metric=metric,
                              baseline_mean=refmean, proposal_mean=propmean,
                              pct_change_vs_baseline=pct)
                record.update({f"diff_{name}": value for name, value in stats.items()})
                contrasts.append(record)
                for (rep_id, p, b), difference in zip(valid, vals):
                    differences.append(dict(scenario_id=scenario, rep_id=rep_id,
                                            proposal_policy=proposal, baseline_policy=baseline,
                                            metric=metric, proposal=p, baseline=b,
                                            difference=difference))
    return summaries, contrasts, differences


def size_production(contrasts, precision):
    target_metrics = precision["targets"]
    default_primary = (("BOOTH_VARIANT_A", "FCFS_COMPAT"),
                       ("BOOTH_VARIANT_B", "FCFS_COMPAT"),
                       ("BOOTH_VARIANT_B", "BOOTH_VARIANT_A"))
    primary = {tuple(pair) for pair in precision.get("primary_contrasts", default_primary)}
    chosen = [c for c in contrasts
              if c["scenario_id"] in precision["environments"]
              and c["metric"] in target_metrics
              and (c["proposal_policy"], c["baseline_policy"]) in primary]
    expected = {(environment, proposal, baseline, metric)
                for environment in precision["environments"]
                for proposal, baseline in primary
                for metric in target_metrics}
    actual = {(c["scenario_id"], c["proposal_policy"], c["baseline_policy"], c["metric"])
              for c in chosen}
    if "primary_contrasts" in precision and actual != expected:
        raise ValueError(f"Missing configured precision contrasts: {sorted(expected - actual)}")
    plan = []
    for row in chosen:
        sd, n = row["diff_sd"], row["diff_n"]
        target = target_metrics[row["metric"]]
        widths = {str(size): float(student_t.ppf(0.975, size - 1)) * sd / math.sqrt(size)
                  if sd is not None and n >= 2 else None
                  for size in precision["candidate_replications"]}
        feasible = [int(size) for size, hw in widths.items()
                    if hw is not None and hw <= target]
        required = min(feasible) if feasible else None
        plan.append(dict(scenario_id=row["scenario_id"],
                         proposal=row["proposal_policy"], baseline=row["baseline_policy"],
                         metric=row["metric"], pilot_n=n, pilot_sd=sd,
                         target_half_width=target, required_replications=required,
                         planned_half_widths=widths))
    if not plan:
        raise ValueError("Pilot has no eligible precision contrasts")
    selected = precision["maximum"]
    for size in precision["candidate_replications"]:
        if all(p["planned_half_widths"][str(size)] is None or
               p["planned_half_widths"][str(size)] <= p["target_half_width"] for p in plan):
            selected = size
            break
    cap_binding = any(p["planned_half_widths"][str(selected)] is not None and
                      p["planned_half_widths"][str(selected)] > p["target_half_width"] for p in plan)
    return dict(selected_replications=selected, planning_cap=precision["maximum"], cap_binding=cap_binding,
                unavailable_targets=sum(p["pilot_n"] < 2 for p in plan),
                basis="fixed from disjoint pilot",
                contrasts=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=MODEL / "configs" / "scenarios.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("pilot", "production", "all"), default="all")
    parser.add_argument("--replications", type=int, default=None,
                        help="Optional override for the number of production replications")
    args = parser.parse_args()
    spec = json.loads(args.config.read_text(encoding="utf-8"))
    precision = spec["precision_plan"]
    output = args.output_dir
    protected = (HERE / "results" / "accepted").resolve()
    if output.resolve() == protected or protected in output.resolve().parents:
        parser.error("The accepted results are protected; choose a different output directory.")
    output.mkdir(parents=True, exist_ok=True)
    pilot_ids = list(range(spec.get("pilot_replications", 10)))
    if args.phase in ("pilot", "all"):
        _, _, contrast, _ = run_batch(spec, pilot_ids, output / "pilot", "pilot")
        plan = size_production(contrast, precision)
        plan["config_sha256"] = digest(args.config)
        plan["source_sha256"] = {p.name: digest(p) for p in sorted((MODEL / "src").glob("*.py"))}
        (output / "production_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in plan.items() if k != "contrasts"}, indent=2), flush=True)
    if args.phase in ("production", "all"):
        plan = json.loads((output / "production_plan.json").read_text(encoding="utf-8"))
        if plan["config_sha256"] != digest(args.config):
            raise ValueError("Configuration changed after pilot")
        if plan["source_sha256"] != {p.name: digest(p) for p in sorted((MODEL / "src").glob("*.py"))}:
            raise ValueError("Model source changed after pilot")
        n = args.replications or plan["selected_replications"]
        first = spec.get("production_first_rep_id", 1000)
        production_ids = list(range(first, first + n))
        if set(pilot_ids) & set(production_ids):
            raise ValueError("Pilot and production IDs overlap")
        _, _, contrast, manifest = run_batch(spec, production_ids, output / "production", "production")
        targets = []
        for row in contrast:
            primary = (row["proposal_policy"], row["baseline_policy"]) in {
                tuple(pair) for pair in precision["primary_contrasts"]
            }
            if primary and row["scenario_id"] in precision["environments"] and row["metric"] in precision["targets"]:
                hw = row["diff_half_width"]
                targets.append(dict(scenario_id=row["scenario_id"],
                                    proposal=row["proposal_policy"], baseline=row["baseline_policy"],
                                    metric=row["metric"], valid_pairs=row["diff_n"],
                                    achieved_half_width=hw,
                                    target=precision["targets"][row["metric"]],
                                    achieved=row["diff_n"] == n and hw is not None
                                    and hw <= precision["targets"][row["metric"]]))
        summary = dict(replications=n, diagnostic_override=args.replications is not None,
                       config_sha256=digest(args.config), goals=targets,
                       all_goals_met=all(r["achieved"] for r in targets))
        (output / "precision_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({"runs": manifest["total_replication_runs"],
                          "all_planned_precision_goals_met": summary["all_goals_met"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
