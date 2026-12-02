"""Shared test fixtures and conservation assertions."""

import math
import sys
from dataclasses import asdict
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from src.schema import (  # noqa: E402
    Channel, PartyRecord, PartyStatus, ResourceState, ScenarioConfig,
)


def config(**overrides):
    args = dict(
        scenario_id="V2_DETERMINISTIC", policy_id="FCFS_COMPAT",
        initial_state_mode="empty_start", num_booths_4=1, num_booths_6=0,
        counter_bars=(), horizon_close_min=240.0, horizon_drain_min=330.0,
        clean_mean_booth4_min=2.0, clean_mean_booth6_min=3.0,
        clean_mean_counter_min=2.0,
    )
    args.update(overrides)
    return ScenarioConfig(**args)


def party(pid, size=4, at=0.0, **overrides):
    args = dict(
        party_id=pid, channel=Channel.WALK_IN, party_size=size,
        rank_time=at, checkin_time=at, slot_time=None,
        raw_dining_duration=10.0, will_respond_call1=True, call1_resp_delay=0.0,
        will_return_if_skipped=False, return_delay_after_skip=1.0,
        will_respond_recall=True, recall_resp_delay=0.0,
        base_cleaning_Scale=1.0, incident_flag=0,
    )
    args.update(overrides)
    return PartyRecord(**args)


def occupant(pid, ids, residual, size=4, start=None, **overrides):
    args = dict(is_initial_occupant=True)
    if start is not None:
        args.update(seat_time=start, raw_dining_duration=residual - start)
    args.update(overrides)
    p = party(pid, size, at=min(-100.0, start or 0.0), **args)
    return p, tuple(ids), residual


def exogenous_record(p):
    """All preassigned attributes, including initial origin and withdrawal."""
    fields = (
        "party_id", "channel", "party_size", "rank_time", "slot_time", "checkin_time",
        "raw_dining_duration", "will_respond_call1", "call1_resp_delay",
        "will_return_if_skipped", "return_delay_after_skip", "will_respond_recall",
        "recall_resp_delay", "base_cleaning_Scale", "incident_flag",
        "is_initial_occupant", "is_initial_waiter", "withdrawal_time", "seat_time",
    )
    return {name: getattr(p, name) for name in fields}


def complete_tape(tape):
    parties, seated, cleaners = tape
    return (
        [asdict(p) for p in parties],
        [(asdict(p), ids, remaining) for p, ids, remaining in seated],
        cleaners,
    )


AREA_FIELDS = (
    "occupied_person_seat_min", "occupied_spare_seat_min", "offered_seat_min",
    "dirty_waiting_seat_min", "cleaning_seat_min", "held_idle_seat_min",
    "ready_idle_seat_min",
)
GROUP_KEYS = {
    "ALL", "SIZE_1_2", "SIZE_3_4", "SIZE_5_6", "SIZE_7_12",
    "CHANNEL_WALK_IN", "CHANNEL_RESERVATION",
}
OUTCOME_KEYS = {
    "cohort_parties", "cohort_persons", "seated_close", "seated_drain",
    "seated_persons_close", "seated_persons_drain", "unfinished_close",
    "unfinished_drain", "expired_drain", "withdrawn_drain",
    "skipped_parties", "returned_parties", "skip_events", "return_events",
}


def assert_accounting(case, sim, out):
    """Verify party conservation and seat-minute accounting on simulation outputs."""
    case.assertEqual(out.interface_version, "P5_INTERFACE_V2")
    case.assertTrue(math.isclose(sum(getattr(out, n) for n in AREA_FIELDS),
                                out.total_seat_minutes_window,
                                rel_tol=1e-10, abs_tol=1e-8))
    case.assertTrue(out.party_conservation_ok)
    case.assertTrue(out.seat_minute_conservation_ok)
    records = [p for p in sim.parties_by_id.values() if not p.is_initial_occupant]
    case.assertEqual(len(records), out.total_generated_parties)
    for counts in (out.status_counts_at_close, out.status_counts_at_drain):
        case.assertEqual(set(counts), {s.value for s in PartyStatus})
        case.assertEqual(sum(counts.values()), len(records))
        case.assertTrue(all(type(n) is int and n >= 0 for n in counts.values()))
    for mapping in (out.class_outcome_counts, out.window_class_counts):
        case.assertEqual(set(mapping), GROUP_KEYS)
        keys = OUTCOME_KEYS if mapping is out.class_outcome_counts else {
            "seated_parties", "seated_persons",
        }
        for group in mapping.values():
            case.assertEqual(set(group), keys)
            case.assertTrue(all(type(n) is int and n >= 0 for n in group.values()))
        for name, all_value in mapping["ALL"].items():
            case.assertEqual(all_value, sum(mapping[g][name] for g in (
                "SIZE_1_2", "SIZE_3_4", "SIZE_5_6", "SIZE_7_12")))
            case.assertEqual(all_value, sum(mapping[g][name] for g in (
                "CHANNEL_WALK_IN", "CHANNEL_RESERVATION")))
    case.assertEqual(set(out.initial_waiter_counts), OUTCOME_KEYS)
    for group in (out.class_outcome_counts["ALL"], out.initial_waiter_counts):
        case.assertEqual(group["cohort_parties"],
                         group["seated_drain"] + group["expired_drain"]
                         + group["withdrawn_drain"] + group["unfinished_drain"])
    c = out.class_outcome_counts["ALL"]
    w = out.initial_waiter_counts
    case.assertEqual(c["cohort_parties"], out.eval_cohort_parties)
    case.assertEqual(c["cohort_persons"], out.eval_cohort_persons)
    for suffix in ("close", "drain"):
        case.assertEqual(getattr(out, "parties_seated_" + suffix),
                         c["seated_" + suffix] + w["seated_" + suffix])
        case.assertEqual(getattr(out, "persons_served_" + suffix),
                         c["seated_persons_" + suffix] + w["seated_persons_" + suffix])
    case.assertEqual(out.window_class_counts["ALL"]["seated_parties"],
                     out.parties_seated_close)
    case.assertEqual(out.window_class_counts["ALL"]["seated_persons"],
                     out.persons_served_close)
    active_ids = set()
    for p in sim.parties_by_id.values():
        if p.seat_time is None or p.is_initial_occupant:
            continue
        case.assertGreaterEqual(p.assigned_capacity, p.party_size)
        case.assertEqual(len(p.assigned_resources), len(set(p.assigned_resources)))
        if p.status == PartyStatus.SEATED:
            case.assertTrue(active_ids.isdisjoint(p.assigned_resources))
            active_ids.update(p.assigned_resources)
    for rid, unit in sim.resources_by_id.items():
        if unit.state == ResourceState.OCCUPIED:
            p = sim.parties_by_id[unit.current_party_id]
            case.assertIn(rid, p.assigned_resources)
            case.assertEqual(p.status, PartyStatus.SEATED)
