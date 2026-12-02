"""Verify matched simulation results and generate the report LaTeX tables."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path, PureWindowsPath


BASE = "BASE_ABANDON_90"
POLICIES = {
    "Reference": r"\earliest",
    "A": r"\widepriority",
    "B": r"\frontpriority",
    "Safeguard": r"\guardpriority",
}
SCENARIOS = {
    BASE: "Baseline evening",
    "SENS_DEMAND_PLUS20": "20\\% more demand",
    "SENS_ONE_CLEANER": "One cleaner",
    "SENS_INCIDENTS_ABSENCE": "Incidents and absences",
    "SENS_LARGE_PARTIES_HOLDS": "Large parties and holds",
    "SENS_EMPTY_START": "Empty start",
    "SENS_WALKIN_RELABEL": "Check-ins as walk-ins",
    "SENS_SIZE3_ENRICHED": "More parties of three",
    "SENS_BOOKING_PROFILE": "Japanese booking profile",
    "SENS_NO_ABANDONMENT": "Abandonment disabled",
}
PEOPLE = "persons_served_close"
SMALL_WAIT = "mean_wait_size_1_2_min"
MID_WAIT = "mean_wait_size_3_4_min"
SEATED = "small_seated_by_drain_pct"
LEFT = "small_abandoned_pct"
SPARE = "occupied_spare_seat_min"
UNFINISHED = "unfinished_at_drain_count"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_close(actual, expected, context):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError((context, actual, expected))


def check_table(file, cells, paired):
    output = {}
    for row in rows(file):
        scenario, metric = row["scenario"], row["metric"]
        label = row["contrast"] if paired else row["policy"]
        key = (scenario, label, metric)
        if key in output:
            raise AssertionError(("duplicate summary", key))
        if paired:
            policy, reference = label.split(" - ")
            first, second = cells[scenario, policy], cells[scenario, reference]
            observations = [
                float(first[rep][metric]) - float(second[rep][metric])
                for rep in sorted(first)
                if first[rep][metric] and second[rep][metric]
            ]
        else:
            first = cells[scenario, label]
            observations = [float(first[rep][metric]) for rep in sorted(first) if first[rep][metric]]
        if len(observations) != int(row["n"]):
            raise AssertionError((scenario, label, metric, "invalid denominator"))
        if not observations:
            output[key] = None
            continue
        mean = statistics.mean(observations)
        se = statistics.stdev(observations) / math.sqrt(len(observations)) if len(observations) > 1 else 0.0
        width = 1.96 * se
        for field, actual in (("mean", mean), ("se", se), ("ci95_low_z", mean - width),
                              ("ci95_high_z", mean + width)):
            require_close(actual, float(row[field]), (scenario, label, metric, field))
        output[scenario, label, metric] = (mean, mean - width, mean + width)
    return output


def fmt(value, signed=False, digits=2):
    if value == 0:
        return f"{0:.{digits}f}"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return text.replace("-", r'\symbol{"2212}')


def interval(values):
    return "[" + ", ".join(fmt(value) for value in values[1:]) + "]"


def ci(values, split=False):
    return fmt(values[0], signed=True) + (r"\newline " if split else " ") + interval(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--prior-s8", type=Path, help="Course-expansion results directory")
    parser.add_argument("--source-root", type=Path, help="Verify recorded source SHA-256 hashes against this directory")
    parser.add_argument("--report-tex", type=Path, help="Optional new path for generated numerical tables")
    args = parser.parse_args()
    run = args.results
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["master_seed"] == 20261106
    assert manifest["patience_stream"] == 107
    start, last, count = manifest["replication_ids"]
    assert start == 1000 and 2 <= count <= 160 and last == start + count - 1
    assert manifest["verified_s8_match_runs"] in (0, 4 * count)
    assert len(manifest["scenarios"]) == len(SCENARIOS)
    assert {case["label"] for case in manifest["scenarios"]} == set(SCENARIOS)
    for case in manifest["scenarios"]:
        assert case["patience_mean_min"] == (None if case["label"] == "SENS_NO_ABANDONMENT" else 90)
    if args.source_root:
        root = args.source_root.resolve()
        for name, expected in manifest["source_sha256"].items():
            path = root.joinpath(*PureWindowsPath(name).parts).resolve()
            assert path.is_relative_to(root) and sha(path) == expected, name
    expected_outputs = {"replication_metrics.csv", "cell_summary.csv", "paired_contrasts.csv"}
    assert set(manifest["outputs_sha256"]) == expected_outputs
    for name, expected in manifest["outputs_sha256"].items():
        assert sha(run / name) == expected, name
    cells = {}
    for row in rows(run / "replication_metrics.csv"):
        cell = cells.setdefault((row["scenario"], row["policy"]), {})
        rep = int(row["rep_id"])
        assert rep not in cell
        cell[rep] = row
        totals = sum(int(row[m]) for m in (
            "small_seated_by_drain", "small_admin_expired", "small_abandoned", "small_unfinished"
        ))
        assert totals == int(row["small_eligible"])
        assert int(row["withdrawn_parties_count"]) == int(row["small_abandoned"])
        if totals:
            require_close(100 * int(row["small_abandoned"]) / totals, float(row[LEFT]), rep)
            require_close(100 * int(row["small_seated_by_drain"]) / totals, float(row[SEATED]), rep)

    assert set(cells) == {(s, p) for s in SCENARIOS for p in POLICIES}
    assert manifest["total_runs"] == len(cells) * count
    for (scenario, _), cell in cells.items():
        assert set(cell) == set(range(start, last + 1))
        for rep, row in cell.items():
            reference = cells[scenario, "Reference"][rep]
            for field in ("base_input_sha256", "input_sha256", "cohort_sha256"):
                assert row[field] == reference[field], (scenario, rep, field)
            if scenario == "SENS_NO_ABANDONMENT":
                assert row["base_input_sha256"] == cells[BASE, "Reference"][rep]["base_input_sha256"]
                assert int(row["small_abandoned"]) == 0

    results = check_table(run / "cell_summary.csv", cells, paired=False)
    differences = check_table(run / "paired_contrasts.csv", cells, paired=True)
    assert len(results) == 720 and len(differences) == 900
    replays = set()
    if args.prior_s8:
        prior = args.prior_s8
        old_manifest = json.loads((prior / "run_manifest.json").read_text(encoding="utf-8"))
        assert sha(prior / "replication_metrics.csv") == old_manifest["output_sha256"]["replication_metrics.csv"]
        for row in rows(prior / "replication_metrics.csv"):
            rep = int(row["rep_id"])
            if row["environment"] != "S8_ABANDONMENT" or not start <= rep <= last:
                continue
            key = (row["policy"], rep)
            assert key not in replays
            replays.add(key)
            replay = cells[BASE, row["policy"]][rep]
            for field in ("base_input_sha256", "input_sha256", "cohort_sha256"):
                assert row[field] == replay[field], (key, field)
            for metric in (PEOPLE, SMALL_WAIT, MID_WAIT, LEFT, SEATED, "mean_wait_checkin_min"):
                if row[metric] or replay[metric]:
                    require_close(float(row[metric]), float(replay[metric]), (key, metric))
        assert len(replays) == len(POLICIES) * count

    print(f"Checked {manifest['total_runs']} runs, {len(results)} cell summaries, "
          f"{len(differences)} contrasts and {len(replays)} baseline replays.")
    if args.report_tex is None:
        return

    def level(policy, metric, digits=2):
        return fmt(results[BASE, policy, metric][0], digits=digits)

    def paired(scenario, label, metric):
        return differences[scenario, label, metric]

    def tex_row(*entries):
        return " & ".join(entries) + r"\\"

    baseline_gain = paired(BASE, "B - Reference", PEOPLE)
    baseline_left = paired(BASE, "B - Reference", LEFT)
    head_to_head = paired(BASE, "A - B", PEOPLE)
    head_left = paired(BASE, "A - B", LEFT)
    booking = paired("SENS_BOOKING_PROFILE", "B - Reference", LEFT)
    peak = paired("SENS_DEMAND_PLUS20", "B - A", PEOPLE)
    peak_left = paired("SENS_DEMAND_PLUS20", "B - A", LEFT)
    no_clock = paired("SENS_NO_ABANDONMENT", "B - Reference", SMALL_WAIT)
    text = {
        "levelrows": "\n".join(
            tex_row(name, *(level(policy, m) for m in (PEOPLE, SMALL_WAIT, MID_WAIT, SEATED, LEFT)))
            for policy, name in POLICIES.items()
        ),
        "contrastrows": "\n".join(
            tex_row(POLICIES[policy], *(ci(paired(BASE, f"{policy} - Reference", m), split=True)
                                       for m in (PEOPLE, SMALL_WAIT, LEFT)))
            for policy in ("A", "B", "Safeguard")
        ),
        "sensrows": "\n".join(
            tex_row(name, *(ci(paired(scenario, f"{p} - Reference", m), split=True)
                            for p in ("A", "B") for m in (PEOPLE, LEFT)))
            for scenario, name in SCENARIOS.items()
        ),
        "gain": fmt(baseline_gain[0]),
        "gainci": interval(baseline_gain),
        "walkaway": fmt(baseline_left[0]),
        "walkawayci": interval(baseline_left),
        "smallwait": fmt(paired(BASE, "B - Reference", SMALL_WAIT)[0]),
        "midwait": fmt(-paired(BASE, "B - Reference", MID_WAIT)[0]),
        "headlead": (
            f"Against front-first larger-party priority, queue-wide larger-party priority seats "
            f"{fmt(head_to_head[0])} more people {interval(head_to_head)} and adds "
            f"{fmt(head_left[0])} percentage points of small-party abandonment {interval(head_left)}. "
            "The throughput interval crosses zero."
        ),
        "servicemeasure": (
            f"At the end of follow-up, an average of {level('B', UNFINISHED)} admitted parties remain "
            f"unseated with live tickets under front-first priority, versus "
            f"{level('Reference', UNFINISHED)} under earliest-compatible seating."
        ),
        "sparemeasure": (
            f"Front-first priority uses space more fully. Unfilled places in occupied seating "
            f"account for {level('B', SPARE, 1)} seat-minutes versus "
            f"{level('Reference', SPARE, 1)} with earliest-compatible seating."
        ),
        "precisionmeasure": (
            f"The baseline front-first contrast has interval half-widths of "
            f"{fmt(baseline_gain[2] - baseline_gain[0])} people and "
            f"{fmt(baseline_left[2] - baseline_left[0])} percentage points of abandonment."
        ),
        "sensinterpretation": (
            f"With 20\\% higher demand, front-first minus queue-wide priority changes throughput by "
            f"{ci(peak)} people and small-party abandonment by {ci(peak_left)} pp. "
            f"The Japanese profile changes the front-first abandonment penalty to {ci(booking)} pp. "
            f"With abandonment disabled, front-first adds {fmt(no_clock[0])} minutes "
            f"{interval(no_clock)} to seated small-party waits. Keep the wait and abandonment "
            "results together when judging service."
        ),
    }
    with args.report_tex.open("x", encoding="ascii") as stream:
        stream.write("% Generated from checked replication rows by prepare_report_results.py.\n"
                     + "".join("\\newcommand{\\" + key + "}{%\n" + value + "\n}\n" for key, value in text.items()))
    print(text["sensinterpretation"])


if __name__ == "__main__":
    main()
