"""Exogenous Common Random Number (CRN) generator for Sushiro DES.

Uses numpy.random.SeedSequence([master_seed, rep_id, stream_id]) with six disjoint
substreams (101..106) so policy changes never alter any party's arrival time,
booking rank, party size, call response, return timing, dining duration, or
turnover cleaning duration.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from .schema import (
    Channel,
    CompositeSetSpec,
    PartyRecord,
    PartyStatus,
    ResourceState,
    ResourceType,
    ResourceUnit,
    ScenarioConfig,
)


def _lognormal_params(mean: float, sd: float) -> Tuple[float, float]:
    var = sd * sd
    sigma2 = math.log(1.0 + var / (mean * mean))
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    return mu, sigma


def build_layout_resources(config: ScenarioConfig) -> Tuple[List[ResourceUnit], List[CompositeSetSpec]]:
    """Construct the physical booth and counter resource graph plus composite sets."""
    config.validate()
    resources: List[ResourceUnit] = []
    for i in range(1, config.num_booths_4 + 1):
        resources.append(
            ResourceUnit(
                resource_id=f"B4_{i:02d}",
                resource_type=ResourceType.BOOTH,
                capacity=4,
            )
        )
    for i in range(1, config.num_booths_6 + 1):
        resources.append(
            ResourceUnit(
                resource_id=f"B6_{i:02d}",
                resource_type=ResourceType.BOOTH,
                capacity=6,
            )
        )
    seat_counter = 1
    for bar_idx, bar_len in enumerate(config.counter_bars, start=1):
        bar_id = f"BAR_{chr(64 + bar_idx)}"
        for pos in range(1, bar_len + 1):
            resources.append(
                ResourceUnit(
                    resource_id=f"C_{seat_counter:02d}",
                    resource_type=ResourceType.COUNTER,
                    capacity=1,
                    bar_id=bar_id,
                    position_index=pos,
                )
            )
            seat_counter += 1

    # Define feasible seat combinations for parties of 7-12.
    composite_specs: List[CompositeSetSpec] = []
    if config.num_booths_6 >= 1 and len(config.counter_bars) >= 1 and config.counter_bars[0] >= 3:
        composite_specs.append(
            CompositeSetSpec(
                composite_id="COMP_7_9_A",
                min_party_size=7,
                max_party_size=9,
                resource_ids=("B6_01", "C_01", "C_02", "C_03"),
                total_capacity=9,
            )
        )
    if config.num_booths_6 >= 2 and len(config.counter_bars) >= 2 and config.counter_bars[1] >= 3:
        bar1_len = config.counter_bars[0]
        c_ids = tuple(f"C_{bar1_len + k:02d}" for k in (1, 2, 3))
        composite_specs.append(
            CompositeSetSpec(
                composite_id="COMP_7_9_B",
                min_party_size=7,
                max_party_size=9,
                resource_ids=("B6_02",) + c_ids,
                total_capacity=9,
            )
        )
    if config.num_booths_6 >= 2:
        composite_specs.append(
            CompositeSetSpec(
                composite_id="COMP_10_12_B6B6",
                min_party_size=10,
                max_party_size=12,
                resource_ids=("B6_01", "B6_02"),
                total_capacity=12,
            )
        )
    if config.num_booths_6 >= 1 and config.num_booths_4 >= 1:
        composite_specs.append(
            CompositeSetSpec(
                composite_id="COMP_10_B6B4",
                min_party_size=10,
                max_party_size=10,
                resource_ids=("B6_01", "B4_01"),
                total_capacity=10,
            )
        )

    supported = {
        size for spec in composite_specs
        for size in range(spec.min_party_size, spec.max_party_size + 1)
    }
    generated_large = {
        size for probs in (config.walkin_size_probs, config.reservation_size_probs)
        for size, probability in enumerate(probs, start=1)
        if size > 6 and probability > 0
    }
    if config.large_party_prob > 0:
        generated_large.update(size for size, p in config.large_party_size_probs if p > 0)
    if generated_large - supported:
        raise ValueError("Layout has no composite for a generated large-party size")
    return resources, composite_specs


def _draw_party_size(
    rng: np.random.Generator,
    base_probs: Tuple[float, ...],
    large_party_prob: float,
    large_party_size_probs: Tuple[Tuple[int, float], ...],
) -> int:
    u_large = float(rng.random())
    if large_party_prob > 0.0 and u_large < large_party_prob:
        sizes = [p[0] for p in large_party_size_probs]
        weights = np.array([p[1] for p in large_party_size_probs], dtype=float)
        weights = weights / weights.sum()
        return int(rng.choice(sizes, p=weights))
    probs = np.array(base_probs, dtype=float)
    probs = probs / probs.sum()
    return int(rng.choice(np.arange(1, len(probs) + 1), p=probs))


def _draw_party_exogenous_attributes(
    party_id: int,
    channel: Channel,
    rank_time: float,
    slot_time: Optional[float],
    checkin_time: Optional[float],
    config: ScenarioConfig,
    rng_attr: np.random.Generator,
    rng_turn: np.random.Generator,
    forced_size: Optional[int] = None,
    is_initial_occupant: bool = False,
) -> PartyRecord:
    base_probs = (
        config.reservation_size_probs
        if channel == Channel.RESERVATION
        else config.walkin_size_probs
    )
    drawn_size = _draw_party_size(
        rng_attr,
        base_probs=base_probs,
        large_party_prob=config.large_party_prob if not is_initial_occupant else 0.0,
        large_party_size_probs=config.large_party_size_probs,
    )
    party_size = int(forced_size if forced_size is not None else drawn_size)

    if party_size <= 2:
        d_idx = 0
    elif party_size <= 4:
        d_idx = 1
    elif party_size <= 6:
        d_idx = 2
    else:
        d_idx = 3

    mu_d, sig_d = _lognormal_params(config.dining_means_min[d_idx], config.dining_sds_min[d_idx])
    raw_dining = float(rng_attr.lognormal(mean=mu_d, sigma=sig_d))

    resp_prob = (
        config.reservation_call1_resp_prob
        if channel == Channel.RESERVATION
        else config.walkin_call1_resp_prob
    )
    will_respond_call1 = bool(float(rng_attr.random()) < resp_prob)
    call1_resp_delay = float(rng_attr.uniform(0.01, 0.07))  # within 5/60 = 0.0833 min

    will_return = bool(float(rng_attr.random()) < config.skip_return_prob)
    mu_r, sig_r = _lognormal_params(config.skip_return_mean_min, config.skip_return_sd_min)
    return_delay = float(rng_attr.lognormal(mean=mu_r, sigma=sig_r))
    will_respond_recall = bool(float(rng_attr.random()) < config.recall_resp_prob)
    recall_resp_delay = float(rng_attr.uniform(0.01, 0.06))

    # Pre-draw unit-mean Gamma cleaning multiplier and incident Bernoulli from rng_turn
    shape = config.clean_gamma_shape
    base_clean_scale = float(rng_turn.gamma(shape=shape, scale=1.0 / shape))
    incident_flag = int(float(rng_turn.random()) < config.incident_prob)

    return PartyRecord(
        party_id=party_id,
        channel=channel,
        party_size=party_size,
        rank_time=rank_time,
        slot_time=slot_time,
        checkin_time=checkin_time,
        raw_dining_duration=raw_dining,
        will_respond_call1=will_respond_call1,
        call1_resp_delay=call1_resp_delay,
        will_return_if_skipped=will_return,
        return_delay_after_skip=return_delay,
        will_respond_recall=will_respond_recall,
        recall_resp_delay=recall_resp_delay,
        base_cleaning_Scale=base_clean_scale,
        incident_flag=incident_flag,
        is_initial_occupant=is_initial_occupant,
    )


def generate_replication_inputs(
    config: ScenarioConfig,
    rep_id: int,
    master_seed: int = 20261105,
) -> Tuple[List[PartyRecord], List[Tuple[PartyRecord, Tuple[str, ...], float]], int]:
    """Generate the future tape before boundary attributes, independent of policy.

    Returns:
        parties: Future arrival/booking records followed by separate boundary waiters.
        initial_seated: List of (PartyRecord, assigned_resource_ids, remaining_dining_min) at t=0.
        effective_cleaners: Integer count of available cleaners for this shift.
    """
    resources, _ = build_layout_resources(config)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0
           for v in (master_seed, rep_id)):
        raise ValueError("Seed and replication ID must be nonnegative integers")
    rng_init = np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, rep_id, 101])))
    rng_walk = np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, rep_id, 102])))
    rng_res = np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, rep_id, 103])))
    rng_attr = np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, rep_id, 104])))
    rng_turn = np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, rep_id, 105])))
    rng_staff = np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, rep_id, 106])))

    # 1. Shift-level cleaner attendance draw (stream 106)
    present_cleaners = 0
    for _ in range(config.scheduled_cleaners):
        if float(rng_staff.random()) >= config.cleaner_absent_prob:
            present_cleaners += 1
    effective_cleaners = present_cleaners

    party_id_seq = 1
    initial_seated: List[Tuple[PartyRecord, Tuple[str, ...], float]] = []
    parties: List[PartyRecord] = []

    # Future IDs and streams 102-105 never depend on boundary population size.
    blocks = [
        (0.0, min(60.0, config.horizon_close_min), config.walkin_rates_per_min[0]),
        (60.0, min(180.0, config.horizon_close_min), config.walkin_rates_per_min[1]),
        (180.0, config.horizon_close_min, config.walkin_rates_per_min[2]),
    ]
    walkin_times: List[float] = []
    for b_start, b_end, rate in blocks:
        if rate <= 0.0 or b_end <= b_start:
            continue
        t_cur = b_start
        while True:
            inter = float(rng_walk.exponential(scale=1.0 / rate))
            t_cur += inter
            if t_cur >= b_end:
                break
            walkin_times.append(t_cur)

    # 4. Generate scheduled reservation cohort (stream 103)
    res_raw: List[Tuple[float, float, Optional[float]]] = []
    slot_step = config.reservation_slot_interval_min
    num_slots = int(math.ceil(config.horizon_close_min / slot_step))
    for s_idx in range(num_slots):
        slot_t = s_idx * slot_step
        if slot_t >= config.horizon_close_min:
            continue
        if slot_t < 60.0:
            mean_bookings = config.reservation_Slot_means[0]
        elif slot_t < 180.0:
            mean_bookings = config.reservation_Slot_means[1]
        else:
            mean_bookings = config.reservation_Slot_means[2]
        if mean_bookings <= 0.0:
            continue
        n_book = int(rng_res.poisson(lam=mean_bookings))
        for _ in range(n_book):
            lead_min = float(rng_res.uniform(180.0, 2880.0))
            rank_t = slot_t - lead_min
            is_noshow = bool(float(rng_res.random()) < config.reservation_noshow_prob)
            offset = float(np.clip(rng_res.normal(loc=-3.0, scale=6.0), -15.0, 20.0))
            # First-slot check-ins begin at the modeled opening boundary.
            # Exclude late check-ins rather than clamping them to closing time.
            chk_t = None if is_noshow else max(0.0, slot_t + offset)
            res_raw.append((rank_t, slot_t, chk_t))

    # Build PartyRecord objects in deterministic sequence so stream 104/105 draws stay aligned
    for rank_t, slot_t, chk_t in res_raw:
        p = _draw_party_exogenous_attributes(
            party_id=party_id_seq,
            channel=Channel.RESERVATION,
            rank_time=rank_t,
            slot_time=slot_t,
            checkin_time=chk_t,
            config=config,
            rng_attr=rng_attr,
            rng_turn=rng_turn,
        )
        party_id_seq += 1
        parties.append(p)

    for arr_t in walkin_times:
        p = _draw_party_exogenous_attributes(
            party_id=party_id_seq,
            channel=Channel.WALK_IN,
            rank_time=arr_t,
            slot_time=None,
            checkin_time=arr_t,
            config=config,
            rng_attr=rng_attr,
            rng_turn=rng_turn,
        )
        party_id_seq += 1
        parties.append(p)

    if config.initial_state_mode == "warm_evening_start":
        init_specs = [
            ((f"B4_{i:02d}",), size)
            for i, size in enumerate((3, 4, 2, 4, 3), start=1)
            if i <= config.num_booths_4
        ]
        if config.num_booths_6:
            init_specs.append((("B6_01",), 5))
        offset = 0
        for bar_length in config.counter_bars[:2]:
            if bar_length >= 2:
                init_specs.append(((f"C_{offset + 1:02d}", f"C_{offset + 2:02d}"), 2))
            elif bar_length == 1:
                init_specs.append(((f"C_{offset + 1:02d}",), 1))
            if bar_length >= 4:
                init_specs.append(((f"C_{offset + 4:02d}",), 1))
            offset += bar_length
        known_ids = {r.resource_id for r in resources}
        for r_ids, size in init_specs:
            if not set(r_ids) <= known_ids:
                raise ValueError("Warm population references a missing resource")
            p = _draw_party_exogenous_attributes(
                party_id_seq, Channel.WALK_IN, -60.0, None, -60.0, config,
                rng_attr, rng_turn, forced_size=size, is_initial_occupant=True,
            )
            residual = min(float(rng_init.uniform(10.0, 48.0)), p.capped_dining_duration)
            p.seat_time = -(p.capped_dining_duration - residual)
            p.checkin_time = p.seat_time - float(rng_init.uniform(5.0, 15.0))
            p.rank_time = p.checkin_time
            initial_seated.append((p, r_ids, residual))
            party_id_seq += 1
        for w_idx in range(4):
            origin = -4.0 + 0.5 * w_idx
            p = _draw_party_exogenous_attributes(
                party_id_seq, Channel.WALK_IN, origin, None, origin, config,
                rng_attr, rng_turn,
            )
            p.is_initial_waiter = True
            p.eligible_time = origin
            parties.append(p)
            party_id_seq += 1

    if config.channel_transform == "WALKIN_ONLY":
        for party in parties:
            if party.checkin_time is not None:
                party.channel = Channel.WALK_IN
                party.rank_time = party.checkin_time
                party.slot_time = None
    return parties, initial_seated, effective_cleaners
