"""Core data schemas, enums, and configuration dataclasses for Sushiro DES."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import math
from numbers import Integral, Real
from typing import Dict, List, Optional, Tuple


class Channel(str, Enum):
    RESERVATION = "RESERVATION"
    WALK_IN = "WALK_IN"


class PartyStatus(str, Enum):
    BOOKED_UNARRIVED = "BOOKED_UNARRIVED"
    CHECKED_IN_WAIT_SLOT = "CHECKED_IN_WAIT_SLOT"
    ACTIVE_ELIGIBLE = "ACTIVE_ELIGIBLE"
    CALLED_PENDING = "CALLED_PENDING"
    SKIPPED_INACTIVE = "SKIPPED_INACTIVE"
    SEATED = "SEATED"
    COMPLETED = "COMPLETED"
    EXPIRED = "EXPIRED"
    NO_SHOW_UNARRIVED = "NO_SHOW_UNARRIVED"
    OUT_OF_SCOPE_SIZE = "OUT_OF_SCOPE_SIZE"
    WITHDRAWN = "WITHDRAWN"


class ResourceType(str, Enum):
    BOOTH = "BOOTH"
    COUNTER = "COUNTER"


class ResourceState(str, Enum):
    READY = "READY"
    HELD_READY = "HELD_READY"
    OFFERED = "OFFERED"
    OCCUPIED = "OCCUPIED"
    DIRTY_WAITING = "DIRTY_WAITING"
    CLEANING = "CLEANING"


class EventPriority(IntEnum):
    """Deterministic FEL priority order at equal timestamps."""
    HORIZON_SNAPSHOT = 0
    PARTY_DEPARTURE = 10
    CLEANING_COMPLETE = 20
    CALL_ACCEPT_SEAT = 25
    CALL_TIMEOUT = 30
    PARTY_WITHDRAWAL = 35
    EXPIRY_DEADLINE = 40
    PARTY_RETURN_NOTIFY = 60
    SLOT_ELIGIBLE = 70
    PARTY_CHECKIN_ARRIVAL = 80
    RESERVATION_NOSHOW_CHECK = 85
    SIMULATION_END = 99


@dataclass
class PartyRecord:
    """Single dining party entity with immutable original rank_key."""
    party_id: int
    channel: Channel
    party_size: int
    rank_time: float
    slot_time: Optional[float]
    checkin_time: Optional[float]
    # Preassigned exogenous random attributes for strict CRN alignment
    raw_dining_duration: float
    will_respond_call1: bool
    call1_resp_delay: float
    will_return_if_skipped: bool
    return_delay_after_skip: float
    will_respond_recall: bool
    recall_resp_delay: float
    base_cleaning_Scale: float
    incident_flag: int
    is_initial_occupant: bool = False

    # Dynamic simulation state
    status: PartyStatus = PartyStatus.BOOKED_UNARRIVED
    eligible_time: Optional[float] = None
    first_call_time: Optional[float] = None
    last_call_time: Optional[float] = None
    skip_time: Optional[float] = None
    return_notify_time: Optional[float] = None
    expiry_deadline: Optional[float] = None
    seat_time: Optional[float] = None
    depart_time: Optional[float] = None
    expired_time: Optional[float] = None
    assigned_resources: Tuple[str, ...] = field(default_factory=tuple)
    assigned_capacity: int = 0
    call_count: int = 0
    skip_count: int = 0
    bypass_count: int = 0
    active_call_token: int = 0
    claimed_composite_id: Optional[str] = None
    withdrawal_time: Optional[float] = None
    withdraw_time: Optional[float] = None
    return_count: int = 0
    is_initial_waiter: bool = False

    @property
    def channel_tie_order(self) -> int:
        return 0 if self.channel == Channel.RESERVATION else 1

    @property
    def rank_key(self) -> Tuple[float, int, int]:
        """Immutable original booking/ticket precedence key."""
        return (self.rank_time, self.channel_tie_order, self.party_id)

    @property
    def capped_dining_duration(self) -> float:
        return min(float(self.raw_dining_duration), 60.0)

    @property
    def hit_60m_cap(self) -> bool:
        return float(self.raw_dining_duration) >= 60.0


@dataclass
class ResourceUnit:
    """Single physical booth or individual counter seat."""
    resource_id: str
    resource_type: ResourceType
    capacity: int
    bar_id: Optional[str] = None
    position_index: Optional[int] = None
    state: ResourceState = ResourceState.READY
    current_party_id: Optional[int] = None
    occupied_party_size: int = 0
    held_by_party_id: Optional[int] = None
    held_composite_id: Optional[str] = None
    last_seat_time: Optional[float] = None
    last_dirty_time: Optional[float] = None
    last_clean_start_time: Optional[float] = None


@dataclass(frozen=True)
class CompositeSetSpec:
    """Pre-declared feasible multi-resource set for large parties (sizes 7-12)."""
    composite_id: str
    min_party_size: int
    max_party_size: int
    resource_ids: Tuple[str, ...]
    total_capacity: int


@dataclass
class ScenarioConfig:
    """Complete self-contained configuration for a scenario and seating policy."""
    scenario_id: str
    policy_id: str
    description: str = ""
    horizon_close_min: float = 240.0
    horizon_drain_min: float = 330.0
    call_allowance_min: float = 5.0 / 60.0
    return_validity_min: float = 30.0
    dining_cap_min: float = 60.0
    noshow_grace_min: float = 30.0
    initial_state_mode: str = "warm_evening_start"
    large_party_hold_mode: str = "NONE"
    # Layout counts
    num_booths_4: int = 8
    num_booths_6: int = 2
    counter_bars: Tuple[int, ...] = (6, 6)
    # Arrival rates across [0,60), [60,180), [180,240)
    walkin_rates_per_min: Tuple[float, float, float] = (0.32, 0.44, 0.28)
    reservation_slot_interval_min: float = 15.0
    reservation_Slot_means: Tuple[float, float, float] = (1.8, 2.5, 1.5)
    reservation_noshow_prob: float = 0.06
    # Party size probabilities for sizes 1..6 (and optional 7..12)
    walkin_size_probs: Tuple[float, ...] = (0.22, 0.34, 0.18, 0.16, 0.06, 0.04)
    reservation_size_probs: Tuple[float, ...] = (0.06, 0.28, 0.24, 0.26, 0.10, 0.06)
    large_party_prob: float = 0.0
    large_party_size_probs: Tuple[Tuple[int, float], ...] = (
        (7, 0.25), (8, 0.25), (9, 0.15), (10, 0.20), (11, 0.10), (12, 0.05)
    )
    # Call and return parameters
    walkin_call1_resp_prob: float = 0.88
    reservation_call1_resp_prob: float = 0.92
    skip_return_prob: float = 0.65
    skip_return_mean_min: float = 11.0
    skip_return_sd_min: float = 6.0
    recall_resp_prob: float = 0.96
    # Dining duration lognormal mean/sd by size group: 1-2, 3-4, 5-6, 7-12
    dining_means_min: Tuple[float, float, float, float] = (38.0, 45.0, 49.0, 53.0)
    dining_sds_min: Tuple[float, float, float, float] = (10.0, 11.0, 11.0, 10.0)
    # Cleaning & staffing parameters
    scheduled_cleaners: int = 2
    cleaner_absent_prob: float = 0.0
    clean_mean_counter_min: float = 1.8
    clean_mean_booth4_min: float = 3.2
    clean_mean_booth6_min: float = 4.2
    clean_gamma_shape: float = 4.0
    incident_prob: float = 0.0
    incident_multiplier: float = 2.5
    # Safeguard thresholds
    safeguard_max_bypasses: int = 4
    safeguard_wait_min: float = 25.0
    safeguard_base_variant: str = "BOOTH_VARIANT_A"
    channel_transform: str = "NONE"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate scenario configuration fields."""
        policies = {
            "FCFS_COMPAT", "BOOTH_VARIANT_A", "BOOTH_VARIANT_B",
            "BOOTH_SAFEGUARD_FAIRNESS",
        }
        if not isinstance(self.scenario_id, str) or not self.scenario_id:
            raise ValueError("scenario_id must be a nonempty string")
        if self.policy_id not in policies:
            raise ValueError("Unknown policy_id")
        if self.safeguard_base_variant not in {"BOOTH_VARIANT_A", "BOOTH_VARIANT_B"}:
            raise ValueError("Safeguard base must be variant A or B")
        if self.initial_state_mode not in {"warm_evening_start", "empty_start"}:
            raise ValueError("Unknown initial_state_mode")
        if self.large_party_hold_mode not in {"NONE", "OBSERVABLE_HOLD"}:
            raise ValueError("Unknown large_party_hold_mode")
        if self.channel_transform not in {"NONE", "WALKIN_ONLY"}:
            raise ValueError("Unknown channel_transform")

        def number(name: str, value: float, minimum: float = 0.0,
                   strict: bool = False) -> None:
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value)
                    or (value <= minimum if strict else value < minimum)):
                raise ValueError(f"Invalid {name}: {value!r}")

        for name in (
            "horizon_close_min", "horizon_drain_min", "call_allowance_min",
            "return_validity_min", "dining_cap_min", "reservation_slot_interval_min",
            "skip_return_mean_min", "clean_mean_counter_min", "clean_mean_booth4_min",
            "clean_mean_booth6_min", "clean_gamma_shape", "incident_multiplier",
        ):
            number(name, getattr(self, name), strict=True)
        for name in ("noshow_grace_min", "skip_return_sd_min", "safeguard_wait_min"):
            number(name, getattr(self, name))
        if self.horizon_close_min > self.horizon_drain_min:
            raise ValueError("close must not exceed drain")
        if (self.call_allowance_min != 5.0 / 60.0
                or self.return_validity_min != 30.0 or self.dining_cap_min != 60.0):
            raise ValueError("Call allowance (5s), return window (30 min), and dining cap (60 min) are fixed")
        for name in (
            "reservation_noshow_prob", "large_party_prob", "walkin_call1_resp_prob",
            "reservation_call1_resp_prob", "skip_return_prob", "recall_resp_prob",
            "cleaner_absent_prob", "incident_prob",
        ):
            value = getattr(self, name)
            number(name, value)
            if value > 1:
                raise ValueError(f"{name} must be at most one")
        for name, value in (
            ("num_booths_4", self.num_booths_4), ("num_booths_6", self.num_booths_6),
            ("scheduled_cleaners", self.scheduled_cleaners),
            ("safeguard_max_bypasses", self.safeguard_max_bypasses),
            *((f"counter_bars[{i}]", n) for i, n in enumerate(self.counter_bars)),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name, length, strict in (
            ("walkin_rates_per_min", 3, False), ("reservation_Slot_means", 3, False),
            ("dining_means_min", 4, True), ("dining_sds_min", 4, False),
        ):
            values = getattr(self, name)
            if len(values) != length:
                raise ValueError(f"{name} requires {length} entries")
            for value in values:
                number(name, value, strict=strict)
        for name in ("walkin_size_probs", "reservation_size_probs"):
            values = getattr(self, name)
            if not 1 <= len(values) <= 12:
                raise ValueError(f"Invalid {name} length")
            for value in values:
                number(name, value)
            if not math.isclose(sum(values), 1.0, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"{name} must sum to one")
        sizes = set()
        for size, probability in self.large_party_size_probs:
            if (isinstance(size, bool) or not isinstance(size, Integral)
                    or not 7 <= size <= 12 or size in sizes):
                raise ValueError("Large-party sizes must be distinct integers in 7..12")
            sizes.add(size)
            number("large_party_size_probs", probability)
        if not math.isclose(sum(p for _, p in self.large_party_size_probs), 1.0,
                            rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("large_party_size_probs must sum to one")


@dataclass
class ReplicationOutput:
    """Per-replication output summary and diagnostics."""
    scenario_id: str
    policy_id: str
    rep_id: int
    master_seed: int
    effective_cleaners: int
    # Evaluation cohort excludes initial waiters and requires 0 <= eligibility < close.
    total_generated_parties: int
    eval_cohort_parties: int
    eval_cohort_persons: int
    parties_seated_close: int
    persons_served_close: int
    parties_seated_drain: int
    persons_served_drain: int
    skipped_parties_count: int
    returned_parties_count: int
    expired_parties_count: int
    noshow_parties_count: int
    unfinished_at_close_count: int
    unfinished_at_drain_count: int
    out_of_scope_count: int
    # Waiting time metrics (minutes)
    mean_wait_checkin_min: float
    p50_wait_checkin_min: float
    p90_wait_checkin_min: float
    mean_wait_elig_seated_min: float
    all_cohort_elig_delay_min: float
    # Stratified check-in wait by party size class (seated in eval cohort)
    mean_wait_size_1_2_min: float
    p90_wait_size_1_2_min: float
    mean_wait_size_3_4_min: float
    p90_wait_size_3_4_min: float
    mean_wait_size_5_6_min: float
    p90_wait_size_5_6_min: float
    mean_wait_size_7_12_min: float
    # Channel waits
    mean_wait_walkin_min: float
    mean_wait_reservation_min: float
    mean_res_post_elig_delay_min: float
    mean_res_booking_lead_min: float
    # Bypass & cap diagnostics
    mean_bypasses_small_1_2: float
    max_bypasses_small_1_2: int
    p90_bypasses_small_1_2: float
    fraction_hit_60m_cap: float
    # Seat-minute areas on [0, T_close)
    total_seat_minutes_window: float
    occupied_person_seat_min: float
    occupied_spare_seat_min: float
    offered_seat_min: float
    dirty_waiting_seat_min: float
    cleaning_seat_min: float
    held_idle_seat_min: float
    ready_idle_seat_min: float
    seat_utilization_effective: float
    booth_spare_ratio_when_occupied: float
    time_avg_active_queue_len: float
    # Conservation checks
    party_conservation_ok: bool
    seat_minute_conservation_ok: bool
    trace_events: List[Dict[str, object]] = field(default_factory=list)
    interface_version: str = "P5_INTERFACE_V2"
    withdrawn_parties_count: int = 0
    skip_events_count: int = 0
    return_events_count: int = 0
    seated_in_service_at_close_count: int = 0
    seated_in_service_at_drain_count: int = 0
    restricted_elig_delay_min: float = float("nan")
    booth_occupied_capacity_seat_min: float = 0.0
    booth_occupied_spare_seat_min: float = 0.0
    counter_fragmentation_seat_min_2: float = 0.0
    counter_fragmentation_seat_min_3: float = 0.0
    booked_reservation_parties: int = 0
    initial_state_counts: Dict[str, int] = field(default_factory=dict)
    status_counts_at_close: Dict[str, int] = field(default_factory=dict)
    status_counts_at_drain: Dict[str, int] = field(default_factory=dict)
    class_outcome_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    cohort_parties_seated_close: int = 0
    cohort_persons_served_close: int = 0
    initial_waiter_parties_seated_close: int = 0
    initial_waiter_persons_served_close: int = 0
    initial_waiter_parties_seated_drain: int = 0
    initial_waiter_persons_served_drain: int = 0
    window_class_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    initial_waiter_counts: Dict[str, int] = field(default_factory=dict)
    initial_waiter_wait_metrics: Dict[str, float] = field(default_factory=dict)
