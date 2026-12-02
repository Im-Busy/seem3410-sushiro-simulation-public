"""Discrete-event simulator for restaurant seating policies."""

from __future__ import annotations

import copy
import heapq
import math
from numbers import Integral, Real
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .generators import build_layout_resources, generate_replication_inputs
from .policies import (
    find_contiguous_counter_runs,
    select_best_composite_set_observable,
    select_party_for_booth,
)
from .schema import (
    Channel, CompositeSetSpec, EventPriority, PartyRecord, PartyStatus,
    ReplicationOutput, ResourceState, ResourceType, ResourceUnit, ScenarioConfig,
)


UNFINISHED = {
    PartyStatus.ACTIVE_ELIGIBLE, PartyStatus.CALLED_PENDING,
    PartyStatus.SKIPPED_INACTIVE,
}
GROUPS = (
    "ALL", "SIZE_1_2", "SIZE_3_4", "SIZE_5_6", "SIZE_7_12",
    "CHANNEL_WALK_IN", "CHANNEL_RESERVATION",
)


class SushiroSimulator:
    """One evening; each instance owns private copies of its exogenous inputs."""

    def __init__(
        self, config: ScenarioConfig, parties: List[PartyRecord],
        initial_seated: List[Tuple[PartyRecord, Tuple[str, ...], float]],
        effective_cleaners: int, rep_id: int = 0, master_seed: int = 20261105,
        record_trace: bool = False,
    ) -> None:
        self.config = copy.deepcopy(config)
        self.config.validate()
        if (isinstance(effective_cleaners, bool)
                or not isinstance(effective_cleaners, Integral) or effective_cleaners < 0):
            raise ValueError("effective_cleaners must be a nonnegative integer")
        self.rep_id = rep_id
        self.master_seed = master_seed
        self.record_trace = record_trace
        self.effective_cleaners = int(effective_cleaners)
        self.now = 0.0
        self.last_area_time = 0.0
        self.window_closed = False
        self._has_run = False
        self._event_seq = 0
        self._call_token_seq = 0
        self._task_token_seq = 0
        self.fel: List[Tuple[float, int, int, str, Dict[str, object]]] = []
        self.resources, self.composite_specs = build_layout_resources(self.config)
        self.resources_by_id = {r.resource_id: r for r in self.resources}
        self.composite_by_id = {s.composite_id: s for s in self.composite_specs}
        self.total_seats = sum(r.capacity for r in self.resources)
        self.parties = copy.deepcopy(parties)
        copied_initial = copy.deepcopy(initial_seated)
        self.initial_parties = [item[0] for item in copied_initial]
        self._initial_assignments = [
            (p.party_id, tuple(ids), remaining) for p, ids, remaining in copied_initial
        ]
        all_parties = self.initial_parties + self.parties
        ids = [p.party_id for p in all_parties]
        if (any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Party IDs must be unique integers across all populations")
        self.parties_by_id = {p.party_id: p for p in all_parties}
        for party in self.initial_parties:
            party.is_initial_occupant = True
        self._eligibility: Dict[int, Optional[float]] = {}
        self._validate_inputs()
        self._original_ranks = {p.party_id: p.rank_key for p in all_parties}
        self._cohort_ids = {
            p.party_id for p in self.parties
            if not p.is_initial_waiter and self._eligibility[p.party_id] is not None
            and 0 <= self._eligibility[p.party_id] < self.config.horizon_close_min
        }
        self._waiter_ids = {p.party_id for p in self.parties if p.is_initial_waiter}
        self._admitted_ids = self._cohort_ids | self._waiter_ids
        self.busy_cleaners = 0
        self.dirty_queue: List[Tuple[float, Tuple[str, ...], int]] = []
        self.cleaning_jobs: Dict[Tuple[str, ...], Dict[str, object]] = {}
        self._departed_ids = set()
        self._cleaned_ids = set()
        for name in (
            "occupied_person_seat_min", "occupied_spare_seat_min",
            "offered_seat_min", "dirty_waiting_seat_min", "cleaning_seat_min",
            "held_idle_seat_min", "ready_idle_seat_min", "active_queue_area_min",
            "booth_occupied_capacity_seat_min", "booth_occupied_spare_seat_min",
            "counter_fragmentation_seat_min_2", "counter_fragmentation_seat_min_3",
        ):
            setattr(self, name, 0.0)
        self._close_status: Dict[int, PartyStatus] = {}
        self._drain_status: Dict[int, PartyStatus] = {}
        self.unfinished_at_close_count = 0
        self.parties_seated_close = 0
        self.persons_served_close = 0
        self.trace_events: List[Dict[str, object]] = []

    def _exogenous_eligibility(self, p: PartyRecord) -> Optional[float]:
        close = self.config.horizon_close_min
        if not 1 <= p.party_size <= 12 or p.checkin_time is None or p.checkin_time >= close:
            return None
        if p.channel == Channel.RESERVATION:
            cutoff = min(p.slot_time + self.config.noshow_grace_min, close)
            if p.slot_time >= close or p.checkin_time > cutoff:
                return None
            return max(p.slot_time, p.checkin_time)
        return p.checkin_time

    @staticmethod
    def _finite(value: object, label: str) -> None:
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value)):
            raise ValueError(f"{label} must be finite")

    def _compatible_assignment(self, p: PartyRecord, ids: Tuple[str, ...]) -> bool:
        if (not ids or len(set(ids)) != len(ids)
                or any(rid not in self.resources_by_id for rid in ids)):
            return False
        units = [self.resources_by_id[rid] for rid in ids]
        if len(units) == 1 and units[0].resource_type == ResourceType.BOOTH:
            return 1 <= p.party_size <= units[0].capacity
        if all(u.resource_type == ResourceType.COUNTER for u in units):
            positions = sorted(u.position_index for u in units)
            return (
                1 <= p.party_size <= 3 and len(units) == p.party_size
                and len({u.bar_id for u in units}) == 1
                and positions == list(range(positions[0], positions[0] + len(units)))
            )
        return any(
            set(ids) == set(spec.resource_ids)
            and spec.min_party_size <= p.party_size <= spec.max_party_size
            and p.party_size <= sum(u.capacity for u in units) == spec.total_capacity
            for spec in self.composite_specs
        )

    def _validate_inputs(self) -> None:
        for p in self.initial_parties + self.parties:
            if (isinstance(p.party_size, bool) or not isinstance(p.party_size, Integral)
                    or p.party_size < 1):
                raise ValueError("Party size must be a positive integer")
            try:
                p.channel = Channel(p.channel)
                p.status = PartyStatus(p.status)
            except ValueError as exc:
                raise ValueError("Invalid party channel or status") from exc
            for name in (
                "rank_time", "raw_dining_duration", "call1_resp_delay",
                "return_delay_after_skip", "recall_resp_delay", "base_cleaning_Scale",
            ):
                self._finite(getattr(p, name), name)
            if p.raw_dining_duration <= 0 or p.base_cleaning_Scale <= 0:
                raise ValueError("Dining duration and cleaning scale must be positive")
            if min(p.call1_resp_delay, p.recall_resp_delay, p.return_delay_after_skip) < 0:
                raise ValueError("Response and return delays cannot be negative")
            if p.incident_flag not in (0, 1):
                raise ValueError("incident_flag must be zero or one")
            for name in ("checkin_time", "slot_time", "seat_time"):
                if getattr(p, name) is not None:
                    self._finite(getattr(p, name), name)
            if p.channel == Channel.WALK_IN and p.checkin_time is None:
                raise ValueError("Walk-in requires a physical check-in")
            if p.channel == Channel.RESERVATION and p.slot_time is None:
                raise ValueError("Reservation requires a slot")
            if p.checkin_time is not None and p.rank_time > p.checkin_time:
                raise ValueError("Original booking/ticket time cannot follow check-in")
        for p in self.parties:
            if p.is_initial_occupant:
                raise ValueError("Initial occupants must use initial_seated")
            eligibility = self._exogenous_eligibility(p)
            self._eligibility[p.party_id] = eligibility
            if p.is_initial_waiter:
                if eligibility is None or eligibility > 0 or p.checkin_time > 0:
                    raise ValueError("Initial waiter must be present and eligible at the boundary")
            elif eligibility is not None and eligibility < 0:
                raise ValueError("Pre-window eligible parties require is_initial_waiter")
            if p.withdrawal_time is not None:
                self._finite(p.withdrawal_time, "withdrawal_time")
                if (eligibility is None or p.withdrawal_time < 0
                        or p.withdrawal_time < eligibility):
                    raise ValueError("Withdrawal requires an admitted party and time >= eligibility")
        occupied = set()
        for pid, ids, residual in self._initial_assignments:
            p = self.parties_by_id[pid]
            self._finite(residual, "initial residual dining")
            allowed_residual = 60.0 if p.seat_time is None else p.capped_dining_duration
            if not 0 < residual <= allowed_residual:
                raise ValueError("Initial residual must be positive and within capped dining")
            if not self._compatible_assignment(p, ids) or occupied & set(ids):
                raise ValueError("Invalid or overlapping initial assignment")
            occupied.update(ids)
            if p.checkin_time is None or p.checkin_time > 0 or p.rank_time > 0:
                raise ValueError("Initial occupant must have checked in by the boundary")
            if p.seat_time is not None:
                if (p.seat_time > 0
                        or not math.isclose(residual - p.seat_time, p.capped_dining_duration,
                                            rel_tol=1e-10, abs_tol=1e-8)):
                    raise ValueError("Initial start, residual and capped total are incoherent")
                if p.checkin_time > p.seat_time or p.rank_time > p.seat_time:
                    raise ValueError("Initial check-in and rank cannot follow seating")
            if p.withdrawal_time is not None or p.is_initial_waiter:
                raise ValueError("Initial occupant cannot also be a withdrawing/waiting party")

    def schedule(self, event_time: float, priority: EventPriority,
                 event_name: str, **payload: object) -> None:
        self._finite(event_time, "event_time")
        if event_time < self.now:
            raise ValueError("Cannot schedule a past event")
        self._event_seq += 1
        heapq.heappush(self.fel, (
            float(event_time), int(priority), self._event_seq, event_name, payload,
        ))

    def _log_trace(self, event_name: str, detail: Dict[str, object]) -> None:
        if self.record_trace:
            self.trace_events.append({
                "time": self.now, "event": event_name,
                "active_queue_ids": [p.party_id for p in self.get_active_eligible_queue()],
                **detail,
            })

    def get_active_eligible_queue(self) -> List[PartyRecord]:
        return sorted(
            (p for p in self.parties if p.status == PartyStatus.ACTIVE_ELIGIBLE),
            key=lambda p: p.rank_key,
        )

    def _fragmented_seats(self, threshold: int) -> int:
        by_bar = {}
        for u in self.resources:
            if u.resource_type == ResourceType.COUNTER:
                by_bar.setdefault(u.bar_id, []).append(u)
        fragmented = 0
        for units in by_bar.values():
            run = 0
            previous = None
            for unit in sorted(units, key=lambda u: u.position_index):
                ready = unit.state == ResourceState.READY and unit.held_by_party_id is None
                if not ready or (previous is not None and unit.position_index != previous + 1):
                    fragmented += run if run < threshold else 0
                    run = 0
                if ready:
                    run += 1
                previous = unit.position_index
            fragmented += run if run < threshold else 0
        return fragmented

    def _accumulate_areas_up_to(self, target_time: float) -> None:
        if self.window_closed:
            return
        end = min(target_time, self.config.horizon_close_min)
        dt = end - self.last_area_time
        if dt <= 0:
            return
        for unit in self.resources:
            capacity = unit.capacity
            if unit.state == ResourceState.OCCUPIED:
                used = unit.occupied_party_size
                self.occupied_person_seat_min += used * dt
                self.occupied_spare_seat_min += (capacity - used) * dt
                if unit.resource_type == ResourceType.BOOTH:
                    self.booth_occupied_capacity_seat_min += capacity * dt
                    self.booth_occupied_spare_seat_min += (capacity - used) * dt
            else:
                name = {
                    ResourceState.OFFERED: "offered_seat_min",
                    ResourceState.DIRTY_WAITING: "dirty_waiting_seat_min",
                    ResourceState.CLEANING: "cleaning_seat_min",
                    ResourceState.HELD_READY: "held_idle_seat_min",
                    ResourceState.READY: "ready_idle_seat_min",
                }[unit.state]
                setattr(self, name, getattr(self, name) + capacity * dt)
        self.active_queue_area_min += sum(
            p.status == PartyStatus.ACTIVE_ELIGIBLE for p in self.parties
        ) * dt
        self.counter_fragmentation_seat_min_2 += self._fragmented_seats(2) * dt
        self.counter_fragmentation_seat_min_3 += self._fragmented_seats(3) * dt
        self._log_trace("AREA_INCREMENT", {"from_time": self.last_area_time, "to_time": end})
        self.last_area_time = end

    def _occupy(self, party: PartyRecord, start: float) -> None:
        remaining = party.party_size
        for rid in party.assigned_resources:
            unit = self.resources_by_id[rid]
            unit.state = ResourceState.OCCUPIED
            unit.current_party_id = party.party_id
            unit.occupied_party_size = min(unit.capacity, remaining)
            remaining -= unit.occupied_party_size
            unit.last_seat_time = start
        if remaining != 0:
            raise AssertionError("Assignment did not seat the complete party")

    def _setup_initial_events(self) -> None:
        for pid, ids, residual in self._initial_assignments:
            party = self.parties_by_id[pid]
            party.status = PartyStatus.SEATED
            if party.seat_time is None:
                party.seat_time = 0.0
            party.assigned_resources = ids
            party.assigned_capacity = sum(self.resources_by_id[rid].capacity for rid in ids)
            self._occupy(party, party.seat_time)
            self.schedule(residual, EventPriority.PARTY_DEPARTURE, "PARTY_DEPARTURE", party_id=pid)
        close = self.config.horizon_close_min
        for party in self.parties:
            pid = party.party_id
            if party.party_size > 12:
                party.status = PartyStatus.OUT_OF_SCOPE_SIZE
                continue
            party.status = PartyStatus.BOOKED_UNARRIVED
            party.eligible_time = None
            if party.is_initial_waiter:
                party.status = PartyStatus.ACTIVE_ELIGIBLE
                party.eligible_time = self._eligibility[pid]
            elif party.channel == Channel.RESERVATION and 0 <= party.slot_time < close:
                cutoff = min(party.slot_time + self.config.noshow_grace_min, close)
                self.schedule(cutoff, EventPriority.RESERVATION_NOSHOW_CHECK,
                              "RESERVATION_NOSHOW_CHECK", party_id=pid)
                if party.checkin_time is not None and party.checkin_time < close and party.checkin_time <= cutoff:
                    if party.checkin_time < 0:
                        party.status = PartyStatus.CHECKED_IN_WAIT_SLOT
                    else:
                        self.schedule(party.checkin_time, EventPriority.PARTY_CHECKIN_ARRIVAL,
                                      "PARTY_CHECKIN_ARRIVAL", party_id=pid)
                    self.schedule(party.slot_time, EventPriority.SLOT_ELIGIBLE,
                                  "SLOT_ELIGIBLE", party_id=pid)
            elif party.channel == Channel.WALK_IN and pid in self._cohort_ids:
                self.schedule(party.checkin_time, EventPriority.PARTY_CHECKIN_ARRIVAL,
                              "PARTY_CHECKIN_ARRIVAL", party_id=pid)
            if party.withdrawal_time is not None and party.withdrawal_time <= self.config.horizon_drain_min:
                self.schedule(party.withdrawal_time, EventPriority.PARTY_WITHDRAWAL,
                              "PARTY_WITHDRAWAL", party_id=pid)
        self.schedule(0.0, EventPriority.SLOT_ELIGIBLE, "INITIAL_STATE")
        self.schedule(close, EventPriority.HORIZON_SNAPSHOT, "HORIZON_SNAPSHOT")
        self.schedule(self.config.horizon_drain_min, EventPriority.SIMULATION_END, "SIMULATION_END")

    def _release_party_hold(self, party: PartyRecord) -> None:
        for unit in self.resources:
            if unit.held_by_party_id == party.party_id:
                unit.held_by_party_id = None
                unit.held_composite_id = None
                if unit.state == ResourceState.HELD_READY:
                    unit.state = ResourceState.READY
        party.claimed_composite_id = None

    def _release_offer(self, party: PartyRecord) -> Tuple[str, ...]:
        ids = party.assigned_resources
        for rid in ids:
            unit = self.resources_by_id[rid]
            if unit.state != ResourceState.OFFERED or unit.current_party_id != party.party_id:
                raise AssertionError("Offer ownership is inconsistent")
            unit.state = ResourceState.READY
            unit.current_party_id = None
            unit.occupied_party_size = 0
        party.assigned_resources = ()
        party.assigned_capacity = 0
        return ids

    def _nominal_cleaning(self, ids: Tuple[str, ...], incident_multiplier: float) -> float:
        units = [self.resources_by_id[rid] for rid in ids]
        if all(u.resource_type == ResourceType.COUNTER for u in units):
            mean = self.config.clean_mean_counter_min
        elif any(u.resource_type == ResourceType.BOOTH and u.capacity == 6 for u in units):
            mean = self.config.clean_mean_booth6_min
        else:
            mean = self.config.clean_mean_booth4_min
        return mean * incident_multiplier

    def _revealed_nominal_cleaning(self, ids: Tuple[str, ...], party: PartyRecord) -> float:
        multiplier = 1 + (self.config.incident_multiplier - 1) * party.incident_flag
        return self._nominal_cleaning(ids, multiplier)

    def _compute_cleaning_duration(self, ids: Tuple[str, ...], party: PartyRecord) -> float:
        return self._revealed_nominal_cleaning(ids, party) * party.base_cleaning_Scale

    def _start_available_cleaners(self) -> None:
        while self.busy_cleaners < self.effective_cleaners and self.dirty_queue:
            dirty_time, ids, pid = heapq.heappop(self.dirty_queue)
            party = self.parties_by_id[pid]
            self._task_token_seq += 1
            token = self._task_token_seq
            self.cleaning_jobs[ids] = {
                "resource_ids": ids, "party_id": pid, "clean_start": self.now,
                "nominal_clean_min": self._revealed_nominal_cleaning(ids, party),
                "task_token": token,
            }
            self.busy_cleaners += 1
            for rid in ids:
                unit = self.resources_by_id[rid]
                unit.state = ResourceState.CLEANING
                unit.last_clean_start_time = self.now
            self.schedule(
                self.now + self._compute_cleaning_duration(ids, party),
                EventPriority.CLEANING_COMPLETE, "CLEANING_COMPLETE",
                resource_ids=ids, party_id=pid, task_token=token,
            )
            self._log_trace("CLEANING_START", {
                "party_id": pid, "resources": list(ids), "dirty_time": dirty_time,
            })

    def _observable_context(self) -> Dict[str, object]:
        mean_multiplier = 1 + self.config.incident_prob * (self.config.incident_multiplier - 1)
        context = {
            "captured_at": self.now,
            "cleaning_jobs": [
                {key: row[key] for key in ("resource_ids", "clean_start", "nominal_clean_min")}
                for _, row in sorted(self.cleaning_jobs.items())
            ],
            "dirty_jobs": [
                {
                    "resource_ids": ids, "dirty_time": time, "party_id": pid,
                    "nominal_clean_min": self._revealed_nominal_cleaning(ids, self.parties_by_id[pid]),
                }
                for time, ids, pid in sorted(self.dirty_queue)
            ],
            "occupied_jobs": [], "offered_jobs": [],
        }
        for party in self.initial_parties + self.parties:
            if party.status not in (PartyStatus.SEATED, PartyStatus.CALLED_PENDING):
                continue
            row = {
                "resource_ids": party.assigned_resources, "party_id": party.party_id,
                "party_size": party.party_size,
                "nominal_clean_min": self._nominal_cleaning(party.assigned_resources, mean_multiplier),
            }
            if party.status == PartyStatus.SEATED:
                row["seat_time"] = party.seat_time
                context["occupied_jobs"].append(row)
            else:
                row["offer_deadline"] = party.last_call_time + self.config.call_allowance_min
                context["offered_jobs"].append(row)
        return context

    def _initiate_call(
        self, party: PartyRecord, resource_ids: Tuple[str, ...],
        record_booth_bypasses: bool, active_queue_snapshot: Sequence[PartyRecord],
        booth_cap_for_bypass: int = 0,
    ) -> None:
        if not self._compatible_assignment(party, resource_ids):
            raise AssertionError("Cannot offer an incompatible complete assignment")
        if any(
            self.resources_by_id[rid].state != ResourceState.READY
            or self.resources_by_id[rid].held_by_party_id is not None
            for rid in resource_ids
        ):
            raise AssertionError("Call requires exclusively ready unclaimed resources")
        if record_booth_bypasses:
            for other in active_queue_snapshot:
                if other.party_id == party.party_id:
                    break
                if 1 <= other.party_size <= booth_cap_for_bypass:
                    other.bypass_count += 1
        self._call_token_seq += 1
        party.active_call_token = self._call_token_seq
        party.status = PartyStatus.CALLED_PENDING
        party.call_count += 1
        party.last_call_time = self.now
        party.assigned_resources = resource_ids
        party.assigned_capacity = sum(self.resources_by_id[rid].capacity for rid in resource_ids)
        if party.first_call_time is None:
            party.first_call_time = self.now
            party.expiry_deadline = self.now + self.config.return_validity_min
            self.schedule(party.expiry_deadline, EventPriority.EXPIRY_DEADLINE,
                          "EXPIRY_DEADLINE", party_id=party.party_id)
        for rid in resource_ids:
            unit = self.resources_by_id[rid]
            unit.state = ResourceState.OFFERED
            unit.current_party_id = party.party_id
        first = party.call_count == 1
        responds = party.will_respond_call1 if first else party.will_respond_recall
        delay = party.call1_resp_delay if first else party.recall_resp_delay
        if responds and delay <= self.config.call_allowance_min:
            self.schedule(self.now + delay, EventPriority.CALL_ACCEPT_SEAT, "CALL_ACCEPT_SEAT",
                          party_id=party.party_id, call_token=party.active_call_token)
        else:
            self.schedule(self.now + self.config.call_allowance_min, EventPriority.CALL_TIMEOUT,
                          "CALL_TIMEOUT", party_id=party.party_id, call_token=party.active_call_token)
        self._log_trace("CALL_START", {
            "party_id": party.party_id, "party_size": party.party_size,
            "resources": list(resource_ids), "call_token": party.active_call_token,
            "first_call_time": party.first_call_time, "expiry_deadline": party.expiry_deadline,
        })

    def _update_large_party_holds_and_dispatch(self) -> None:
        self.composite_by_id = {s.composite_id: s for s in self.composite_specs}
        for party in self.parties:
            if party.claimed_composite_id is not None and party.status != PartyStatus.ACTIVE_ELIGIBLE:
                self._release_party_hold(party)
        for party in self.get_active_eligible_queue():
            if not 7 <= party.party_size <= 12:
                continue
            candidates = self.composite_specs
            old_claim = party.claimed_composite_id
            if old_claim is not None:
                candidates = [s for s in candidates if s.composite_id == old_claim]
            candidates = [
                spec for spec in candidates
                if all(
                    rid in self.resources_by_id
                    and self.resources_by_id[rid].state != ResourceState.OFFERED
                    and self.resources_by_id[rid].held_by_party_id in (None, party.party_id)
                    for rid in spec.resource_ids
                )
            ]
            if self.config.large_party_hold_mode == "NONE":
                candidates = [
                    s for s in candidates
                    if all(rid in self.resources_by_id
                           and self.resources_by_id[rid].state in (ResourceState.READY, ResourceState.HELD_READY)
                           for rid in s.resource_ids)
                ]
            if not candidates:
                self._release_party_hold(party)
                continue
            context = self._observable_context()
            best = select_best_composite_set_observable(
                party, candidates, self.resources_by_id, self.now, self.config, {},
                self.effective_cleaners, observable_context=context,
            )
            if best is None:
                self._release_party_hold(party)
                continue
            spec, _ = best
            if old_claim is None and self.config.large_party_hold_mode == "OBSERVABLE_HOLD":
                party.claimed_composite_id = spec.composite_id
                for rid in spec.resource_ids:
                    unit = self.resources_by_id[rid]
                    unit.held_by_party_id = party.party_id
                    unit.held_composite_id = spec.composite_id
                    if unit.state == ResourceState.READY:
                        unit.state = ResourceState.HELD_READY
            if all(self.resources_by_id[rid].state in (ResourceState.READY, ResourceState.HELD_READY)
                   for rid in spec.resource_ids):
                self._release_party_hold(party)
                self._initiate_call(party, spec.resource_ids, False, self.get_active_eligible_queue())

    def dispatch_seating(self) -> None:
        """Assign ready counters, booths, and composite sets to eligible parties."""
        self._update_large_party_holds_and_dispatch()
        counters = [u for u in self.resources if u.resource_type == ResourceType.COUNTER]
        while True:
            queue = self.get_active_eligible_queue()
            for party in queue:
                if 1 <= party.party_size <= 3:
                    runs = find_contiguous_counter_runs(counters, party.party_size)
                    if runs:
                        self._initiate_call(party, runs[0], False, queue)
                        break
            else:
                break
        booths = sorted(
            (u for u in self.resources if u.resource_type == ResourceType.BOOTH),
            key=lambda u: (-u.capacity, u.resource_id),
        )
        for booth in booths:
            if booth.state != ResourceState.READY or booth.held_by_party_id is not None:
                continue
            queue = self.get_active_eligible_queue()
            index = select_party_for_booth(
                queue, booth.capacity, self.config.policy_id, self.now,
                self.config.safeguard_max_bypasses, self.config.safeguard_wait_min,
                self.config.safeguard_base_variant,
            )
            if index is not None:
                self._initiate_call(queue[index], (booth.resource_id,), True, queue, booth.capacity)

    def _state_event(self, name: str, payload: Dict[str, object]) -> None:
        if name == "INITIAL_STATE":
            return
        if name == "HORIZON_SNAPSHOT":
            self._assert_invariants()
            self._close_status = {p.party_id: p.status for p in self.parties}
            self.window_closed = True
            admitted = [p for p in self.parties if p.party_id in self._admitted_ids]
            self.unfinished_at_close_count = sum(p.status in UNFINISHED for p in admitted)
            window = [p for p in admitted if p.seat_time is not None
                      and p.seat_time < self.config.horizon_close_min]
            self.parties_seated_close = len(window)
            self.persons_served_close = sum(p.party_size for p in window)
            self._log_trace("HORIZON_SNAPSHOT", {})
            return
        if name == "SIMULATION_END":
            return
        if name == "CLEANING_COMPLETE":
            ids = tuple(sorted(payload["resource_ids"]))
            job = self.cleaning_jobs.get(ids)
            if job is None or payload.get("task_token", job["task_token"]) != job["task_token"]:
                return
            if payload.get("party_id", job["party_id"]) != job["party_id"]:
                return
            del self.cleaning_jobs[ids]
            self.busy_cleaners -= 1
            self._cleaned_ids.add(job["party_id"])
            for rid in ids:
                unit = self.resources_by_id[rid]
                unit.state = ResourceState.HELD_READY if unit.held_by_party_id is not None else ResourceState.READY
            self._log_trace(name, {"resources": list(ids), "party_id": job["party_id"]})
            return
        pid = int(payload["party_id"])
        party = self.parties_by_id[pid]
        if name == "PARTY_DEPARTURE":
            if party.status != PartyStatus.SEATED:
                return
            party.status = PartyStatus.COMPLETED
            party.depart_time = self.now
            ids = tuple(sorted(party.assigned_resources))
            if pid in self._departed_ids:
                raise AssertionError("Duplicate turnover for a party")
            self._departed_ids.add(pid)
            for rid in ids:
                unit = self.resources_by_id[rid]
                unit.state = ResourceState.DIRTY_WAITING
                unit.current_party_id = None
                unit.occupied_party_size = 0
                unit.last_dirty_time = self.now
            heapq.heappush(self.dirty_queue, (self.now, ids, pid))
            self._log_trace(name, {"party_id": pid, "resources": list(ids)})
        elif name in ("CALL_ACCEPT_SEAT", "CALL_TIMEOUT"):
            token = payload.get("call_token")
            if party.status != PartyStatus.CALLED_PENDING or token != party.active_call_token:
                return
            if name == "CALL_ACCEPT_SEAT":
                if self.now > party.last_call_time + self.config.call_allowance_min:
                    return
                party.status = PartyStatus.SEATED
                party.seat_time = self.now
                self._occupy(party, self.now)
                self.schedule(self.now + party.capped_dining_duration,
                              EventPriority.PARTY_DEPARTURE, "PARTY_DEPARTURE", party_id=pid)
                self._log_trace(name, {"party_id": pid, "resources": list(party.assigned_resources)})
            else:
                released = self._release_offer(party)
                self._release_party_hold(party)
                party.skip_count += 1
                if party.skip_time is None:
                    party.skip_time = self.now
                if self.now >= party.expiry_deadline:
                    party.status = PartyStatus.EXPIRED
                    party.expired_time = self.now
                else:
                    party.status = PartyStatus.SKIPPED_INACTIVE
                    if party.skip_count == 1 and party.will_return_if_skipped:
                        when = self.now + party.return_delay_after_skip
                        if when < party.expiry_deadline:
                            self.schedule(when, EventPriority.PARTY_RETURN_NOTIFY,
                                          "PARTY_RETURN_NOTIFY", party_id=pid, call_token=token)
                self._log_trace(name, {
                    "party_id": pid, "new_status": party.status.value,
                    "released_resources": list(released), "call_token": token,
                })
        elif name == "EXPIRY_DEADLINE":
            if party.status == PartyStatus.SKIPPED_INACTIVE and self.now >= party.expiry_deadline:
                party.status = PartyStatus.EXPIRED
                party.expired_time = self.now
                self._release_party_hold(party)
                self._log_trace("EXPIRY_DEADLINE_EXPIRED", {"party_id": pid})
            else:
                self._log_trace("EXPIRY_DEADLINE_STALE_NOOP", {
                    "party_id": pid, "current_status": party.status.value,
                })
        elif name == "PARTY_RETURN_NOTIFY":
            if (party.status == PartyStatus.SKIPPED_INACTIVE
                    and payload.get("call_token") == party.active_call_token
                    and party.expiry_deadline is not None and self.now < party.expiry_deadline):
                party.status = PartyStatus.ACTIVE_ELIGIBLE
                party.return_notify_time = self.now
                party.return_count += 1
                self._log_trace(name, {"party_id": pid, "restored_rank_key": list(party.rank_key)})
        elif name == "PARTY_WITHDRAWAL":
            if party.status in UNFINISHED:
                if party.status == PartyStatus.CALLED_PENDING:
                    self._release_offer(party)
                self._release_party_hold(party)
                party.status = PartyStatus.WITHDRAWN
                party.withdraw_time = self.now
                self._call_token_seq += 1
                party.active_call_token = self._call_token_seq
                self._log_trace(name, {"party_id": pid})
        elif name == "SLOT_ELIGIBLE":
            if (self.now < self.config.horizon_close_min
                    and party.status == PartyStatus.CHECKED_IN_WAIT_SLOT
                    and pid in self._admitted_ids):
                party.status = PartyStatus.ACTIVE_ELIGIBLE
                party.eligible_time = self._eligibility[pid]
                self._log_trace(name, {"party_id": pid})
        elif name == "PARTY_CHECKIN_ARRIVAL":
            if (self.now >= self.config.horizon_close_min
                    or party.status != PartyStatus.BOOKED_UNARRIVED):
                return
            if party.channel == Channel.RESERVATION:
                if (party.slot_time >= self.config.horizon_close_min
                        or self.now > min(party.slot_time + self.config.noshow_grace_min,
                                         self.config.horizon_close_min)):
                    return
            if pid in self._admitted_ids and self.now >= self._eligibility[pid]:
                party.status = PartyStatus.ACTIVE_ELIGIBLE
                party.eligible_time = self._eligibility[pid]
            elif party.channel == Channel.RESERVATION:
                party.status = PartyStatus.CHECKED_IN_WAIT_SLOT
            self._log_trace(name, {"party_id": pid, "channel": party.channel.value})
        elif name == "RESERVATION_NOSHOW_CHECK":
            if party.status == PartyStatus.BOOKED_UNARRIVED:
                party.status = PartyStatus.NO_SHOW_UNARRIVED
                self._log_trace(name, {"party_id": pid})
        else:
            raise ValueError(f"Unknown event: {name}")

    def _assert_invariants(self) -> None:
        all_parties = self.initial_parties + self.parties
        if (len(self.parties_by_id) != len(all_parties)
                or {p.party_id: p.rank_key for p in all_parties} != self._original_ranks):
            raise AssertionError("Party identity or original rank changed")
        if (len(self.resources_by_id) != len(self.resources)
                or any(self.resources_by_id.get(u.resource_id) is not u for u in self.resources)):
            raise AssertionError("Resource IDs are inconsistent")
        claimed = {}
        for party in all_parties:
            if party.status in (PartyStatus.SEATED, PartyStatus.CALLED_PENDING):
                if not self._compatible_assignment(party, party.assigned_resources):
                    raise AssertionError("Invalid occupied/offered assignment")
                expected = ResourceState.OCCUPIED if party.status == PartyStatus.SEATED else ResourceState.OFFERED
                units = [self.resources_by_id[rid] for rid in party.assigned_resources]
                if (party.assigned_capacity != sum(u.capacity for u in units)
                        or any(u.state != expected or u.current_party_id != party.party_id for u in units)):
                    raise AssertionError("Party/resource ownership mismatch")
                if party.status == PartyStatus.SEATED and sum(u.occupied_party_size for u in units) != party.party_size:
                    raise AssertionError("Person capacity is not conserved")
            if party.claimed_composite_id is not None:
                spec = self.composite_by_id.get(party.claimed_composite_id)
                if spec is None or party.status != PartyStatus.ACTIVE_ELIGIBLE:
                    raise AssertionError("Invalid claim owner")
                for rid in spec.resource_ids:
                    if rid in claimed:
                        raise AssertionError("Overlapping claims")
                    claimed[rid] = party.party_id
        work = {}
        task_parties = []
        for _, ids, pid in self.dirty_queue:
            task_parties.append(pid)
            for rid in ids:
                if rid in work:
                    raise AssertionError("Duplicate dirty/cleaning membership")
                work[rid] = ResourceState.DIRTY_WAITING
        for ids, job in self.cleaning_jobs.items():
            task_parties.append(job["party_id"])
            for rid in ids:
                if rid in work:
                    raise AssertionError("Duplicate dirty/cleaning membership")
                work[rid] = ResourceState.CLEANING
        if (self.busy_cleaners != len(self.cleaning_jobs)
                or not 0 <= self.busy_cleaners <= self.effective_cleaners
                or len(task_parties) != len(set(task_parties))
                or set(task_parties) & self._cleaned_ids
                or set(task_parties) | self._cleaned_ids != self._departed_ids
                or {p.party_id for p in all_parties if p.status == PartyStatus.COMPLETED} != self._departed_ids):
            raise AssertionError("Party turnover/cleaner conservation failed")
        for unit in self.resources:
            if unit.held_by_party_id != claimed.get(unit.resource_id):
                raise AssertionError("Claim membership mismatch")
            if unit.held_by_party_id is None:
                if unit.held_composite_id is not None or unit.state == ResourceState.HELD_READY:
                    raise AssertionError("Unowned held capacity")
            elif (unit.held_composite_id != self.parties_by_id[unit.held_by_party_id].claimed_composite_id
                  or unit.state in (ResourceState.READY, ResourceState.OFFERED)):
                raise AssertionError("Invalid claimed resource state")
            if unit.state in (ResourceState.OCCUPIED, ResourceState.OFFERED):
                party = self.parties_by_id.get(unit.current_party_id)
                if party is None or unit.resource_id not in party.assigned_resources:
                    raise AssertionError("Orphan occupied/offered resource")
                if not 0 <= unit.occupied_party_size <= unit.capacity:
                    raise AssertionError("Invalid occupied person capacity")
            elif unit.current_party_id is not None or unit.occupied_party_size != 0:
                raise AssertionError("Unused resource has a diner")
            if (unit.state in (ResourceState.DIRTY_WAITING, ResourceState.CLEANING)) != (unit.resource_id in work):
                raise AssertionError("Resource/task membership mismatch")
            if unit.resource_id in work and unit.state != work[unit.resource_id]:
                raise AssertionError("Resource/task state mismatch")
        for ids in (self._cohort_ids, self._waiter_ids, self._admitted_ids):
            for pid in ids:
                party = self.parties_by_id[pid]
                if (party.eligible_time != self._eligibility[pid]
                        or party.status not in UNFINISHED | {
                            PartyStatus.SEATED, PartyStatus.COMPLETED,
                            PartyStatus.EXPIRED, PartyStatus.WITHDRAWN,
                        }):
                    if self.now >= self.config.horizon_close_min:
                        raise AssertionError("Admitted cohort/status partition failed")

    def run(self) -> ReplicationOutput:
        if self._has_run:
            raise RuntimeError("A simulator instance can only run once")
        self._has_run = True
        self._setup_initial_events()
        drain = self.config.horizon_drain_min
        while self.fel and self.fel[0][0] <= drain:
            timestamp = self.fel[0][0]
            self._accumulate_areas_up_to(timestamp)
            self.now = timestamp
            while True:
                while self.fel and self.fel[0][0] == timestamp:
                    _, _, _, name, payload = heapq.heappop(self.fel)
                    self._state_event(name, payload)
                # All departures and completions join the FIFO before any cleaner starts.
                self._start_available_cleaners()
                self.dispatch_seating()
                if not self.fel or self.fel[0][0] != timestamp:
                    break
            if timestamp == drain:
                break
        self._assert_invariants()
        self._drain_status = {p.party_id: p.status for p in self.parties}
        self._log_trace("SIMULATION_END", {})
        for party in self.parties:
            self._release_party_hold(party)
        return self._compile_output()

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        return float(np.mean(values)) if len(values) else float("nan")

    @staticmethod
    def _percentile(values: Sequence[float], quantile: float) -> float:
        return float(np.percentile(values, quantile, method="linear")) if len(values) else float("nan")

    @staticmethod
    def _groups(party: PartyRecord) -> Tuple[str, str, str]:
        size = party.party_size
        size_group = "SIZE_1_2" if size <= 2 else "SIZE_3_4" if size <= 4 else "SIZE_5_6" if size <= 6 else "SIZE_7_12"
        return ("ALL", size_group, "CHANNEL_" + party.channel.value)

    def _outcome_counts(self, parties: Sequence[PartyRecord]) -> Dict[str, int]:
        close, drain = self.config.horizon_close_min, self.config.horizon_drain_min
        seated_close = [p for p in parties if p.seat_time is not None and p.seat_time < close]
        seated_drain = [p for p in parties if p.seat_time is not None and p.seat_time <= drain]
        return {
            "cohort_parties": len(parties), "cohort_persons": sum(p.party_size for p in parties),
            "seated_close": len(seated_close), "seated_drain": len(seated_drain),
            "seated_persons_close": sum(p.party_size for p in seated_close),
            "seated_persons_drain": sum(p.party_size for p in seated_drain),
            "unfinished_close": sum(self._close_status[p.party_id] in UNFINISHED for p in parties),
            "unfinished_drain": sum(self._drain_status[p.party_id] in UNFINISHED for p in parties),
            "expired_drain": sum(p.status == PartyStatus.EXPIRED for p in parties),
            "withdrawn_drain": sum(p.status == PartyStatus.WITHDRAWN for p in parties),
            "skipped_parties": sum(p.skip_count > 0 for p in parties),
            "returned_parties": sum(p.return_count > 0 for p in parties),
            "skip_events": sum(p.skip_count for p in parties),
            "return_events": sum(p.return_count for p in parties),
        }

    def _wait_metrics(self, parties: Sequence[PartyRecord]) -> Dict[str, float]:
        seated = [p for p in parties if p.seat_time is not None]
        terminal = []
        restricted = []
        for party in parties:
            origin = max(0.0, self._eligibility[party.party_id])
            end = next((time for time in (
                party.seat_time, party.expired_time, party.withdraw_time,
            ) if time is not None), self.config.horizon_drain_min)
            terminal.append(end - origin)
            restricted.append(
                (party.seat_time if party.seat_time is not None else self.config.horizon_drain_min) - origin
            )
        return {
            "mean_wait_checkin_min": self._mean([p.seat_time - p.checkin_time for p in seated]),
            "mean_wait_elig_seated_min": self._mean([p.seat_time - self._eligibility[p.party_id] for p in seated]),
            "terminal_exposure_min": self._mean(terminal),
            "restricted_elig_delay_min": self._mean(restricted),
        }

    def _compile_output(self) -> ReplicationOutput:
        cohort = [p for p in self.parties if p.party_id in self._cohort_ids]
        waiters = [p for p in self.parties if p.party_id in self._waiter_ids]
        admitted = cohort + waiters
        seated = [p for p in cohort if p.seat_time is not None]
        waits = [p.seat_time - p.checkin_time for p in seated]
        metrics = self._wait_metrics(cohort)
        class_counts = {
            group: self._outcome_counts([p for p in cohort if group in self._groups(p)])
            for group in GROUPS
        }
        initial_counts = self._outcome_counts(waiters)
        operational = self._outcome_counts(admitted)
        window_counts = {
            group: {
                "seated_parties": sum(
                    p.seat_time is not None and p.seat_time < self.config.horizon_close_min
                    for p in admitted if group in self._groups(p)
                ),
                "seated_persons": sum(
                    p.party_size for p in admitted if group in self._groups(p)
                    and p.seat_time is not None and p.seat_time < self.config.horizon_close_min
                ),
            } for group in GROUPS
        }
        statuses_close = {
            status.value: sum(s == status for s in self._close_status.values())
            for status in PartyStatus
        }
        statuses_drain = {
            status.value: sum(s == status for s in self._drain_status.values())
            for status in PartyStatus
        }
        booked = [
            p for p in self.parties if p.channel == Channel.RESERVATION
            and 1 <= p.party_size <= 12
            and 0 <= p.slot_time < self.config.horizon_close_min
        ]
        small_bypasses = [p.bypass_count for p in cohort if p.party_size <= 2]
        expected_area = self.total_seats * self.config.horizon_close_min
        actual_area = sum(getattr(self, name) for name in (
            "occupied_person_seat_min", "occupied_spare_seat_min", "offered_seat_min",
            "dirty_waiting_seat_min", "cleaning_seat_min", "held_idle_seat_min", "ready_idle_seat_min",
        ))
        party_ok = sum(statuses_close.values()) == sum(statuses_drain.values()) == len(self.parties)
        for counts in (class_counts["ALL"], initial_counts, operational):
            party_ok = party_ok and counts["cohort_parties"] == (
                counts["seated_drain"] + counts["expired_drain"]
                + counts["withdrawn_drain"] + counts["unfinished_drain"]
            )
        for field in class_counts["ALL"]:
            party_ok = party_ok and class_counts["ALL"][field] == sum(
                class_counts[group][field] for group in GROUPS[1:5]
            ) == sum(class_counts[group][field] for group in GROUPS[5:])
        for field in ("seated_parties", "seated_persons"):
            party_ok = party_ok and window_counts["ALL"][field] == sum(
                window_counts[group][field] for group in GROUPS[1:5]
            ) == sum(window_counts[group][field] for group in GROUPS[5:])
        party_ok = party_ok and (
            operational["seated_close"] == class_counts["ALL"]["seated_close"] + initial_counts["seated_close"]
            and operational["seated_persons_close"] == class_counts["ALL"]["seated_persons_close"] + initial_counts["seated_persons_close"]
        )
        for population in (cohort, waiters, admitted):
            party_ok = party_ok and sum(p.party_size for p in population) == sum(
                p.party_size for p in population
                if p.status in UNFINISHED | {
                    PartyStatus.SEATED, PartyStatus.COMPLETED, PartyStatus.EXPIRED, PartyStatus.WITHDRAWN,
                }
            )

        def class_wait(low: int, high: int) -> List[float]:
            return [p.seat_time - p.checkin_time for p in seated if low <= p.party_size <= high]

        def ratio(numerator: float, denominator: float) -> float:
            return numerator / denominator if denominator else float("nan")

        return ReplicationOutput(
            scenario_id=self.config.scenario_id, policy_id=self.config.policy_id,
            rep_id=self.rep_id, master_seed=self.master_seed, effective_cleaners=self.effective_cleaners,
            total_generated_parties=len(self.parties),
            eval_cohort_parties=len(cohort), eval_cohort_persons=sum(p.party_size for p in cohort),
            parties_seated_close=operational["seated_close"],
            persons_served_close=operational["seated_persons_close"],
            parties_seated_drain=operational["seated_drain"],
            persons_served_drain=operational["seated_persons_drain"],
            skipped_parties_count=operational["skipped_parties"],
            returned_parties_count=operational["returned_parties"],
            expired_parties_count=operational["expired_drain"],
            noshow_parties_count=statuses_drain[PartyStatus.NO_SHOW_UNARRIVED.value],
            unfinished_at_close_count=operational["unfinished_close"],
            unfinished_at_drain_count=operational["unfinished_drain"],
            out_of_scope_count=statuses_drain[PartyStatus.OUT_OF_SCOPE_SIZE.value],
            mean_wait_checkin_min=metrics["mean_wait_checkin_min"],
            p50_wait_checkin_min=self._percentile(waits, 50),
            p90_wait_checkin_min=self._percentile(waits, 90),
            mean_wait_elig_seated_min=metrics["mean_wait_elig_seated_min"],
            all_cohort_elig_delay_min=metrics["terminal_exposure_min"],
            mean_wait_size_1_2_min=self._mean(class_wait(1, 2)),
            p90_wait_size_1_2_min=self._percentile(class_wait(1, 2), 90),
            mean_wait_size_3_4_min=self._mean(class_wait(3, 4)),
            p90_wait_size_3_4_min=self._percentile(class_wait(3, 4), 90),
            mean_wait_size_5_6_min=self._mean(class_wait(5, 6)),
            p90_wait_size_5_6_min=self._percentile(class_wait(5, 6), 90),
            mean_wait_size_7_12_min=self._mean(class_wait(7, 12)),
            mean_wait_walkin_min=self._mean([p.seat_time - p.checkin_time for p in seated if p.channel == Channel.WALK_IN]),
            mean_wait_reservation_min=self._mean([p.seat_time - p.checkin_time for p in seated if p.channel == Channel.RESERVATION]),
            mean_res_post_elig_delay_min=self._mean([
                p.seat_time - self._eligibility[p.party_id] for p in seated if p.channel == Channel.RESERVATION
            ]),
            mean_res_booking_lead_min=self._mean([p.slot_time - p.rank_time for p in booked]),
            mean_bypasses_small_1_2=self._mean(small_bypasses),
            max_bypasses_small_1_2=max(small_bypasses) if small_bypasses else 0,
            p90_bypasses_small_1_2=self._percentile(small_bypasses, 90),
            fraction_hit_60m_cap=self._mean([float(p.hit_60m_cap) for p in seated]),
            total_seat_minutes_window=expected_area,
            occupied_person_seat_min=self.occupied_person_seat_min,
            occupied_spare_seat_min=self.occupied_spare_seat_min,
            offered_seat_min=self.offered_seat_min, dirty_waiting_seat_min=self.dirty_waiting_seat_min,
            cleaning_seat_min=self.cleaning_seat_min, held_idle_seat_min=self.held_idle_seat_min,
            ready_idle_seat_min=self.ready_idle_seat_min,
            seat_utilization_effective=ratio(self.occupied_person_seat_min, expected_area),
            booth_spare_ratio_when_occupied=ratio(
                self.booth_occupied_spare_seat_min, self.booth_occupied_capacity_seat_min,
            ),
            time_avg_active_queue_len=self.active_queue_area_min / self.config.horizon_close_min,
            party_conservation_ok=bool(party_ok),
            seat_minute_conservation_ok=math.isclose(expected_area, actual_area, rel_tol=1e-10, abs_tol=1e-8),
            trace_events=self.trace_events,
            withdrawn_parties_count=operational["withdrawn_drain"],
            skip_events_count=operational["skip_events"], return_events_count=operational["return_events"],
            seated_in_service_at_close_count=sum(self._close_status[p.party_id] == PartyStatus.SEATED for p in admitted),
            seated_in_service_at_drain_count=sum(self._drain_status[p.party_id] == PartyStatus.SEATED for p in admitted),
            restricted_elig_delay_min=metrics["restricted_elig_delay_min"],
            booth_occupied_capacity_seat_min=self.booth_occupied_capacity_seat_min,
            booth_occupied_spare_seat_min=self.booth_occupied_spare_seat_min,
            counter_fragmentation_seat_min_2=self.counter_fragmentation_seat_min_2,
            counter_fragmentation_seat_min_3=self.counter_fragmentation_seat_min_3,
            booked_reservation_parties=len(booked),
            initial_state_counts={
                "occupant_parties": len(self.initial_parties),
                "occupant_persons": sum(p.party_size for p in self.initial_parties),
                "waiting_parties": len(waiters), "waiting_persons": sum(p.party_size for p in waiters),
            },
            status_counts_at_close=statuses_close, status_counts_at_drain=statuses_drain,
            class_outcome_counts=class_counts,
            cohort_parties_seated_close=class_counts["ALL"]["seated_close"],
            cohort_persons_served_close=class_counts["ALL"]["seated_persons_close"],
            initial_waiter_parties_seated_close=initial_counts["seated_close"],
            initial_waiter_persons_served_close=initial_counts["seated_persons_close"],
            initial_waiter_parties_seated_drain=initial_counts["seated_drain"],
            initial_waiter_persons_served_drain=initial_counts["seated_persons_drain"],
            window_class_counts=window_counts, initial_waiter_counts=initial_counts,
            initial_waiter_wait_metrics=self._wait_metrics(waiters),
        )


def run_single_replication(
    config: ScenarioConfig, rep_id: int, master_seed: int = 20261105,
    record_trace: bool = False,
) -> ReplicationOutput:
    parties, initial_seated, cleaners = generate_replication_inputs(config, rep_id, master_seed)
    return SushiroSimulator(
        config, parties, initial_seated, cleaners, rep_id, master_seed, record_trace,
    ).run()
