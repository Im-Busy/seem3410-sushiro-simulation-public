"""Nominal workload calculations and statistical summary helpers."""

import math
from statistics import NormalDist, mean, stdev

from src.generators import _lognormal_params


METRICS = (
    "persons_served_close", "mean_wait_size_1_2_min", "mean_wait_size_3_4_min",
    "mean_wait_checkin_min", "small_seated_by_drain_pct", "small_abandoned_pct",
)


def capped_lognormal_mean(raw_mean, raw_sd, cap):
    if raw_sd == 0:
        return min(raw_mean, cap)
    mu, sigma = _lognormal_params(raw_mean, raw_sd)
    z = (math.log(cap) - mu) / sigma
    cdf = NormalDist().cdf
    return raw_mean * cdf(z - sigma) + cap * cdf(-z)


def nominal_workload(cfg):
    """Compute nominal workload-to-capacity ratios by seat pool."""
    if (len(cfg.walkin_size_probs) != 6 or len(cfg.reservation_size_probs) != 6
            or cfg.large_party_prob or cfg.horizon_close_min != 240):
        raise ValueError("E1 expects the proposal's size 1-6, 240-minute setup")
    pools = (
        ("Counter seats", (1, 2), sum(cfg.counter_bars), "seat", 1, cfg.clean_mean_counter_min),
        ("Four-seat booths", (3, 4), cfg.num_booths_4, "booth", 4, cfg.clean_mean_booth4_min),
        ("Six-seat booths", (5, 6), cfg.num_booths_6, "booth", 6, cfg.clean_mean_booth6_min),
    )
    seats = sum(cap * seats_each for _, _, cap, _, seats_each, _ in pools)
    duration = [capped_lognormal_mean(mu, sd, cfg.dining_cap_min)
                for mu, sd in zip(cfg.dining_means_min, cfg.dining_sds_min)]

    def row(pool, sizes, cap, unit, walk, booked, dining, cleaning):
        return dict(
            start_min=start, end_min=end, pool=pool, nominal_sizes=sizes,
            capacity=cap, capacity_unit=unit, walkin_parties_per_min=walk,
            scheduled_show_parties_per_min=booked, offered_parties_per_min=walk + booked,
            dining_equiv_units=dining, cleaning_equiv_units=cleaning,
            dining_plus_cleaning_equiv_units=dining + cleaning,
            dining_load_pct=100 * dining / cap,
            total_load_pct=100 * (dining + cleaning) / cap,
        )

    rows = []
    for i, (start, end) in enumerate(((0, 60), (60, 180), (180, 240))):
        walkin = cfg.walkin_rates_per_min[i]
        bookings = cfg.reservation_Slot_means[i] / cfg.reservation_slot_interval_min
        shows = bookings * (1 - cfg.reservation_noshow_prob)
        dining_seats = cleaning_seats = cleaner_load = 0.0
        for j, (pool, sizes, capacity, unit, seats_each, clean_min) in enumerate(pools):
            walk = [walkin * cfg.walkin_size_probs[s - 1] for s in sizes]
            booked = [shows * cfg.reservation_size_probs[s - 1] for s in sizes]
            rates = [a + b for a, b in zip(walk, booked)]
            equivalent = sum(r * (s if unit == "seat" else 1) for r, s in zip(rates, sizes))
            dining, cleaning = equivalent * duration[j], equivalent * clean_min
            dining_seats += dining * seats_each
            cleaning_seats += cleaning * seats_each
            cleaner_load += sum(rates) * clean_min
            rows.append(row(pool, f"{sizes[0]}-{sizes[-1]}", capacity, unit,
                            sum(walk), sum(booked), dining, cleaning))
        rows.append(row("Whole layout", "1-6", seats, "seat", walkin, shows,
                        dining_seats, cleaning_seats))
        rows.append(row("Cleaning crew", "1-6", cfg.scheduled_cleaners, "cleaner",
                        walkin, shows, 0.0, cleaner_load))
    return rows


def normal_interval(values):
    """Compute a 95% normal confidence interval across replications."""
    usable = [v for v in values if v is not None and math.isfinite(v)]
    n = len(usable)
    estimate = mean(usable) if n else None
    se = stdev(usable) / math.sqrt(n) if n > 1 else None
    hw = 1.96 * se if se is not None else None
    return dict(n=n, mean=estimate, se=se, half_width=hw,
                ci95_low=estimate - hw if hw is not None else None,
                ci95_high=estimate + hw if hw is not None else None)


def factorial_effects(y_ll, y_hl, y_lh, y_hh):
    """Cell order is (low, low), (high, low), (low, high), (high, high)."""
    return {
        "bypass_high_minus_low": ((y_hl - y_ll) + (y_hh - y_lh)) / 2,
        "wait_high_minus_low": ((y_lh - y_ll) + (y_hh - y_hl)) / 2,
        "bypass_by_wait": ((y_hh - y_lh) - (y_hl - y_ll)) / 2,
    }


def pareto_members(points):
    """Keys not dominated on smaller waiting and larger throughput."""
    return {
        name for name, (wait, served) in points.items()
        if not any(w <= wait and s >= served and (w < wait or s > served)
                   for w, s in points.values())
    }
