"""Stateless seating allocation policies and composite-set readiness estimators.

Implements:
- FCFS_COMPAT: Earliest-compatible seating in original rank order.
- BOOTH_VARIANT_A: Queue-wide larger-party priority (3-6 anywhere, then 1-2).
- BOOTH_VARIANT_B: Front-first larger-party priority (3-6 in top 3, then 4-6, then any fitting party).
- BOOTH_SAFEGUARD_FAIRNESS: Larger-party priority with small-party bypass and wait limits.
"""

from __future__ import annotations

import heapq
import math
from numbers import Integral, Real
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
from .generators import build_layout_resources
from .schema import CompositeSetSpec, PartyRecord, ResourceState, ResourceType, ResourceUnit, ScenarioConfig


def select_party_for_booth(
    active_queue: Sequence[PartyRecord],
    booth_capacity: int,
    policy_id: str,
    now: float = 0.0,
    max_bypasses: int = 4,
    safeguard_wait_min: float = 25.0,
    safeguard_base_variant: str = "BOOTH_VARIANT_A",
) -> Optional[int]:
    """Return 0-based index into active_queue (already sorted by rank_key) or None.

    Only parties with 1 <= party_size <= booth_capacity can fit a single booth.
    """
    if policy_id not in {
        "FCFS_COMPAT", "BOOTH_VARIANT_A", "BOOTH_VARIANT_B",
        "BOOTH_SAFEGUARD_FAIRNESS",
    }:
        raise ValueError(f"Unknown booth policy_id: {policy_id!r}")
    if safeguard_base_variant not in {"BOOTH_VARIANT_A", "BOOTH_VARIANT_B"}:
        raise ValueError("Safeguard base must be variant A or B")
    n = len(active_queue)
    if n == 0:
        return None

    if policy_id == "FCFS_COMPAT":
        for idx, party in enumerate(active_queue):
            if 1 <= party.party_size <= booth_capacity:
                return idx
        return None

    if policy_id == "BOOTH_SAFEGUARD_FAIRNESS":
        # Check if any 1-2 person party exceeds bypass or post-eligibility wait safeguard
        for idx, party in enumerate(active_queue):
            if 1 <= party.party_size <= min(2, booth_capacity):
                elig_t = party.eligible_time if party.eligible_time is not None else now
                waited = now - elig_t
                if party.bypass_count >= max_bypasses or waited >= safeguard_wait_min:
                    return idx
        # Otherwise delegate to the base variant (A or B)
        policy_id = safeguard_base_variant

    if policy_id == "BOOTH_VARIANT_A":
        # Pass 1: earliest fitting party of size 3..6 anywhere in active_queue
        max_group = min(6, booth_capacity)
        for idx, party in enumerate(active_queue):
            if 3 <= party.party_size <= max_group:
                return idx
        # Pass 2: fallback to earliest compatible smaller party (1..2)
        for idx, party in enumerate(active_queue):
            if 1 <= party.party_size <= min(2, booth_capacity):
                return idx
        return None

    if policy_id == "BOOTH_VARIANT_B":
        max_group = min(6, booth_capacity)
        # Pass 1: earliest fitting 3..6 party among the first three active eligible parties
        front_limit = min(3, n)
        for idx in range(front_limit):
            party = active_queue[idx]
            if 3 <= party.party_size <= max_group:
                return idx
        # Pass 2: search farther (positions 4+, i.e. 0-based idx >= 3) for earliest fitting 4..6
        for idx in range(3, n):
            party = active_queue[idx]
            if 4 <= party.party_size <= max_group:
                return idx
        # Pass 3: select the earliest fitting party of any size.
        for idx, party in enumerate(active_queue):
            if 1 <= party.party_size <= booth_capacity:
                return idx
        return None

    raise ValueError(f"Unknown booth policy_id: {policy_id!r}")


def select_booth_index_from_sizes(
    party_sizes: Sequence[int],
    booth_capacity: int,
    policy_id: str,
) -> Optional[int]:
    """Convenience helper returning 1-based queue position for a list of party sizes."""
    dummy_queue = [
        PartyRecord(
            party_id=i + 1,
            channel="WALK_IN",  # type: ignore[arg-type]
            party_size=int(sz),
            rank_time=float(i),
            slot_time=None,
            checkin_time=float(i),
            raw_dining_duration=40.0,
            will_respond_call1=True,
            call1_resp_delay=0.01,
            will_return_if_skipped=True,
            return_delay_after_skip=10.0,
            will_respond_recall=True,
            recall_resp_delay=0.01,
            base_cleaning_Scale=1.0,
            incident_flag=0,
            eligible_time=float(i),
        )
        for i, sz in enumerate(party_sizes)
    ]
    idx0 = select_party_for_booth(dummy_queue, booth_capacity=booth_capacity, policy_id=policy_id)
    return None if idx0 is None else idx0 + 1


def find_contiguous_counter_runs(
    counter_units: Sequence[ResourceUnit],
    required_seats: int,
) -> List[Tuple[str, ...]]:
    """Return all available READY (unheld) contiguous runs of length required_seats."""
    if required_seats < 1 or required_seats > 3:
        return []
    by_bar: Dict[str, List[ResourceUnit]] = {}
    for unit in counter_units:
        if unit.resource_type == ResourceType.COUNTER and unit.bar_id is not None:
            by_bar.setdefault(unit.bar_id, []).append(unit)
    runs: List[Tuple[str, ...]] = []
    for bar_id in sorted(by_bar.keys()):
        seats = sorted(by_bar[bar_id], key=lambda u: int(u.position_index or 0))
        for start_idx in range(0, len(seats) - required_seats + 1):
            window = seats[start_idx : start_idx + required_seats]
            # Verify consecutive position_index and READY + unheld state
            is_contiguous = all(
                int(window[k].position_index or 0)
                == int(window[0].position_index or 0) + k
                for k in range(required_seats)
            )
            is_ready = all(
                u.state == ResourceState.READY and u.held_by_party_id is None
                for u in window
            )
            if is_contiguous and is_ready:
                runs.append(tuple(u.resource_id for u in window))
    return runs


def _shadow_readiness(
    now: float, config: ScenarioConfig, effective_cleaners: int,
    context: Mapping[str, object],
) -> Tuple[Dict[str, float], Dict[str, ResourceState]]:
    """Schedule observable jobs once over the complete cleaner pool."""
    if (isinstance(effective_cleaners, bool)
            or not isinstance(effective_cleaners, Integral) or effective_cleaners < 0):
        raise ValueError("Invalid effective cleaner count")
    if context.get("captured_at") != now or not math.isfinite(now):
        raise ValueError("Observable snapshot timestamp does not match now")
    groups = (
        ("cleaning_jobs", ResourceState.CLEANING),
        ("dirty_jobs", ResourceState.DIRTY_WAITING),
        ("occupied_jobs", ResourceState.OCCUPIED),
        ("offered_jobs", ResourceState.OFFERED),
    )
    jobs = {}
    membership: Dict[str, ResourceState] = {}
    for key, state in groups:
        rows = context.get(key)
        if not isinstance(rows, (list, tuple)):
            raise ValueError(f"Observable snapshot requires {key}")
        checked = []
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError("Observable jobs must be mappings")
            ids = row.get("resource_ids")
            if (not isinstance(ids, (tuple, list)) or not ids
                    or any(not isinstance(rid, str) or not rid for rid in ids)
                    or len(set(ids)) != len(ids) or set(ids) & membership.keys()):
                raise ValueError("Duplicate or invalid observable job membership")
            mean = row.get("nominal_clean_min")
            if (isinstance(mean, bool) or not isinstance(mean, Real)
                    or not math.isfinite(mean) or mean <= 0):
                raise ValueError("Invalid nominal cleaning work")
            timestamp_key = {
                ResourceState.CLEANING: "clean_start",
                ResourceState.DIRTY_WAITING: "dirty_time",
                ResourceState.OCCUPIED: "seat_time",
                ResourceState.OFFERED: "offer_deadline",
            }[state]
            timestamp = row.get(timestamp_key)
            if (isinstance(timestamp, bool) or not isinstance(timestamp, Real)
                    or not math.isfinite(timestamp)):
                raise ValueError(f"Invalid observable {timestamp_key}")
            if state == ResourceState.OFFERED:
                if timestamp < now:
                    raise ValueError("Unsettled offered job deadline")
            elif timestamp > now:
                raise ValueError("Observed job start is in the future")
            if state != ResourceState.CLEANING:
                party_id = row.get("party_id")
                if isinstance(party_id, bool) or not isinstance(party_id, Integral):
                    raise ValueError("Invalid observable party ID")
            if state in (ResourceState.OCCUPIED, ResourceState.OFFERED):
                size = row.get("party_size")
                if isinstance(size, bool) or not isinstance(size, Integral) or not 1 <= size <= 12:
                    raise ValueError("Invalid observable party size")
            membership.update((rid, state) for rid in ids)
            checked.append(row)
        jobs[key] = checked

    cleaning = jobs["cleaning_jobs"]
    if len(cleaning) > effective_cleaners:
        raise ValueError("Busy cleaners exceed effective staff")
    predicted: Dict[str, float] = {}
    if effective_cleaners == 0:
        return ({rid: math.inf for rid in membership}, membership)
    availability = []
    for slot, row in enumerate(sorted(cleaning, key=lambda j: tuple(sorted(j["resource_ids"])))):
        end = max(now, row["clean_start"] + row["nominal_clean_min"])
        predicted.update((rid, end) for rid in row["resource_ids"])
        availability.append((end, slot))
    availability.extend((now, slot) for slot in range(len(cleaning), effective_cleaners))
    heapq.heapify(availability)

    def assign(row: Mapping[str, object], release: float) -> None:
        available, slot = heapq.heappop(availability)
        end = max(available, release) + row["nominal_clean_min"]
        predicted.update((rid, end) for rid in row["resource_ids"])
        heapq.heappush(availability, (end, slot))

    for row in sorted(jobs["dirty_jobs"], key=lambda j: (
        j["dirty_time"], tuple(sorted(j["resource_ids"])), j["party_id"],
    )):
        assign(row, now)
    future = []
    for row in jobs["occupied_jobs"]:
        elapsed = now - row["seat_time"]
        if elapsed > 60:
            raise ValueError("Occupied job exceeds the known dining cap")
        size = row["party_size"]
        index = 0 if size <= 2 else 1 if size <= 4 else 2 if size <= 6 else 3
        mean_dining = min(config.dining_means_min[index], 60.0)
        release = now + min(max(0.0, 60.0 - elapsed), max(2.0, mean_dining - elapsed))
        future.append((release, tuple(sorted(row["resource_ids"])), row["party_id"], row))
    for row in jobs["offered_jobs"]:
        size = row["party_size"]
        index = 0 if size <= 2 else 1 if size <= 4 else 2 if size <= 6 else 3
        release = row["offer_deadline"] + min(config.dining_means_min[index], 60.0)
        future.append((release, tuple(sorted(row["resource_ids"])), row["party_id"], row))
    for release, _, _, row in sorted(future, key=lambda item: item[:3]):
        assign(row, release)
    return predicted, membership


def _validate_snapshot_membership(
    resources: Mapping[str, ResourceUnit], membership: Mapping[str, ResourceState],
) -> None:
    expected = {
        rid: unit.state for rid, unit in resources.items()
        if unit.state not in (ResourceState.READY, ResourceState.HELD_READY)
    }
    if expected != dict(membership):
        raise ValueError("Snapshot must contain exactly every busy resource once")


def predict_resource_ready_time_observable(
    unit: ResourceUnit,
    now: float,
    config: ScenarioConfig,
    dirty_queue_rank: int,
    effective_cleaners: int,
    *,
    observable_context: Optional[Mapping[str, object]] = None,
) -> float:
    """Predict when a resource will be ready using information observable at `now`."""
    if observable_context is not None:
        predictions, membership = _shadow_readiness(now, config, effective_cleaners, observable_context)
        if unit.state in (ResourceState.READY, ResourceState.HELD_READY):
            if unit.resource_id in membership:
                raise ValueError("Ready resource appears in observable work")
            return now
        if membership.get(unit.resource_id) != unit.state:
            raise ValueError("Snapshot missing queried resource or has wrong state")
        return predictions[unit.resource_id]
    if isinstance(effective_cleaners, bool) or not isinstance(effective_cleaners, Integral) or effective_cleaners < 0:
        raise ValueError("Invalid effective cleaner count")
    if unit.state in (ResourceState.READY, ResourceState.HELD_READY):
        return now
    if effective_cleaners == 0:
        return math.inf
    raise ValueError("Busy resource prediction requires a complete observable snapshot")


def select_best_composite_set_observable(
    party: PartyRecord,
    composite_specs: Sequence[CompositeSetSpec],
    resources_by_id: Dict[str, ResourceUnit],
    now: float,
    config: ScenarioConfig,
    dirty_rank_by_resource: Dict[str, int],
    effective_cleaners: int,
    *,
    observable_context: Optional[Mapping[str, object]] = None,
) -> Optional[Tuple[CompositeSetSpec, float]]:
    """Select the unclaimed feasible composite set with earliest staff-observable predicted readiness."""
    _, catalog = build_layout_resources(config)
    predictions = {}
    if observable_context is not None:
        predictions, membership = _shadow_readiness(now, config, effective_cleaners, observable_context)
        _validate_snapshot_membership(resources_by_id, membership)
    best = None
    seen_ids = set()
    for spec in composite_specs:
        if spec.composite_id in seen_ids:
            raise ValueError("Duplicate composite ID")
        seen_ids.add(spec.composite_id)
        if (not spec.resource_ids or len(set(spec.resource_ids)) != len(spec.resource_ids)
                or any(rid not in resources_by_id for rid in spec.resource_ids)):
            continue
        units = [resources_by_id[rid] for rid in spec.resource_ids]
        capacity = sum(unit.capacity for unit in units)
        graph_admitted = any(
            set(spec.resource_ids) == set(allowed.resource_ids)
            and allowed.min_party_size <= spec.min_party_size <= spec.max_party_size <= allowed.max_party_size
            for allowed in catalog
        )
        if (not graph_admitted or capacity != spec.total_capacity
                or not spec.min_party_size <= party.party_size <= spec.max_party_size
                or not 7 <= party.party_size <= min(12, capacity)):
            continue
        if any(u.state == ResourceState.OFFERED
               or u.held_by_party_id not in (None, party.party_id) for u in units):
            continue
        times = []
        for unit in units:
            if unit.state in (ResourceState.READY, ResourceState.HELD_READY):
                times.append(now)
            elif observable_context is not None:
                times.append(predictions[unit.resource_id])
            else:
                times.append(predict_resource_ready_time_observable(
                    unit, now, config, dirty_rank_by_resource.get(unit.resource_id, 0),
                    effective_cleaners,
                ))
        ready = max(times)
        if math.isfinite(ready) and (best is None or (ready, spec.composite_id) < best[:2]):
            best = (ready, spec.composite_id, spec)
    return None if best is None else (best[2], best[0])
