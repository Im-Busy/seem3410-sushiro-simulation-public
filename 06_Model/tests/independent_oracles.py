"""Reference booth-selection and trace-area fixtures."""

from fractions import Fraction


def booth_choice(sizes, capacity, policy):
    """Rank physically fitting candidates by a declarative preference key."""
    candidates = [(i, size) for i, size in enumerate(sizes) if 1 <= size <= capacity]
    if policy == "FCFS_COMPAT":
        preference = lambda item: (0, item[0])
    elif policy == "BOOTH_VARIANT_A":
        candidates = [item for item in candidates if item[1] <= 6]
        preference = lambda item: (int(item[1] < 3), item[0])
    elif policy == "BOOTH_VARIANT_B":
        def preference(item):
            i, size = item
            tier = 2
            if i < 3 and 3 <= size <= 6:
                tier = 0
            elif i >= 3 and 4 <= size <= 6:
                tier = 1
            return tier, i
    else:
        raise ValueError(policy)
    return min(candidates, key=preference)[0] if candidates else None


# Expected 1-based queue positions for representative booth-selection cases.
BOOTH_CASES = (
    ((3, 1, 1, 4), 4, (1, 1, 1)),
    ((1, 3, 4, 2), 4, (1, 2, 2)),
    ((1, 1, 1, 4), 4, (1, 4, 4)),
    ((2, 4, 3, 2), 4, (1, 2, 2)),
    ((3, 4, 3, 2), 4, (1, 1, 1)),
    ((1, 1, 1, 3, 4), 4, (1, 4, 5)),
    ((1, 1, 1, 3), 4, (1, 4, 1)),
    ((1, 5, 6, 2), 4, (1, 1, 1)),
    ((1, 5, 4, 2), 6, (1, 2, 2)),
    ((7, 7, 7, 3, 4), 4, (4, 4, 5)),
    ((), 4, (None, None, None)),
    ((5, 7), 4, (None, None, None)),
)
POLICIES = ("FCFS_COMPAT", "BOOTH_VARIANT_A", "BOOTH_VARIANT_B")


# Trace H: B4_01 and a two-seat counter, close=50, drain=60, two cleaners.
# P1: size 3, arrive/call=0, accept=1/24, dine=20, clean=4.
# P2: size 1, arrive/accept=5, dine=10, clean=2, C_01.
# P3: size 1, arrive/accept=10, dine=10, clean=2, C_02.
# Entries are (left, right, person, spare, offered, cleaning, ready, frag2, frag3).
TRACE_INTERVALS = (
    (0, Fraction(1, 24), 0, 0, 4, 0, 2, 0, 2),
    (Fraction(1, 24), 5, 3, 1, 0, 0, 2, 0, 2),
    (5, 10, 4, 1, 0, 0, 1, 1, 1),
    (10, 15, 5, 1, 0, 0, 0, 0, 0),
    (15, 17, 4, 1, 0, 1, 0, 0, 0),
    (17, 20, 4, 1, 0, 0, 1, 1, 1),
    (20, Fraction(481, 24), 3, 1, 0, 1, 1, 1, 1),
    (Fraction(481, 24), 22, 0, 0, 0, 5, 1, 1, 1),
    (22, Fraction(577, 24), 0, 0, 0, 4, 2, 0, 2),
    (Fraction(577, 24), 50, 0, 0, 0, 0, 6, 0, 2),
)
TRACE_AREAS = {
    "total_seat_minutes_window": Fraction(300),
    "occupied_person_seat_min": Fraction(80),
    "occupied_spare_seat_min": Fraction(20),
    "offered_seat_min": Fraction(1, 6),
    "dirty_waiting_seat_min": Fraction(0),
    "cleaning_seat_min": Fraction(20),
    "held_idle_seat_min": Fraction(0),
    "ready_idle_seat_min": Fraction(1079, 6),
    "booth_occupied_capacity_seat_min": Fraction(80),
    "booth_occupied_spare_seat_min": Fraction(20),
    "counter_fragmentation_seat_min_2": Fraction(10),
    "counter_fragmentation_seat_min_3": Fraction(76),
}
