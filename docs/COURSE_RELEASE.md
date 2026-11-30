# Sushiro-inspired restaurant seating simulation

This study tests how booth assignment affects people seated during a synthetic
four-hour dinner rush and the service received by each party-size group.
Earliest-compatible seating is the analytical comparator. The Sushiro Hong
Kong app instructions motivate the check-in workflow. Branch allocation,
layout, demand and service parameters remain unverified.

## Inputs and evidence

| Input | Evidence and implementation |
| --- | --- |
| Seating and staff | Assumed 56 seats across eight four-seat booths, two six-seat booths and two six-seat counters. Booths are exclusive. Groups of up to three use contiguous counter seats. Two cleaners handle turnover. |
| Walk-ins and bookings | Assumed blockwise Poisson arrivals and slot counts. Channel-specific categorical party sizes, booking no-shows and check-in offsets generate physical demand. See `src/schema.py`, `src/generators.py` and `configs/scenarios.json` for the values and units. |
| Dining and cleaning | Assumed class-specific lognormal dining capped at 60 minutes and gamma variation in cleaning duration. Dining depends on size; cleaning depends on the resources used. |
| Call and return | Assumed five-second offers and a deadline 30 minutes after the first call. Channel-specific response chances and simulated return delays govern misses. A timely return restores original rank. |
| Patience | Assumed exponential patience with mean 90 minutes for newly eligible solo diners and pairs. Carry-in waiters and larger parties have no patience clock. Ticket expiry and withdrawal are distinct outcomes. |
| Japanese booking sensitivity | Aggregate of 1,014 scheduled visits at 11 Japanese sushi restaurants, January 2, 2016 through May 16, 2017. Filter to sushi restaurants, 17:30 to before 21:30, and sizes 1–6. Pool by visit block and party size, retaining repeated field tuples. Keep the 33.2 expected bookings, walk-in tape assumptions and patience setting fixed. |

Poisson counts allow an assumed peak profile, and the positive duration
families represent variability between parties and turnovers. The inputs
represent scenarios. No branch sample supports a fitted distribution.

Sources: [Sushiro Hong Kong app check-in instructions](https://www.facebook.com/SUSHIROHONGKONG/videos/613189672422879/)
and [Recruit Restaurant Visitor Forecasting data](https://www.kaggle.com/datasets/anvesh525/recruit-restaurant-visitor-forecasting-data).

## Event loop and measures

1. Initialize seated carry-ins with residual dining times, carry-in waiters
   with their existing ranks, and ready resources. Schedule check-in, slot
   eligibility, no-show and eligible patience events. Start the observation
   at minute zero.
2. Advance to the next event time and integrate the old resource and queue
   state. Process the closing snapshot first at minute 240. For ties, process
   departures, cleaning completions, accepted calls, timeouts, withdrawals,
   expiry, returns, slot eligibility, check-ins, and no-show checks in that
   order. Break remaining event ties by scheduling order.
3. Start available cleaners using the dirty-resource queue. Dispatch seating
   with the assigned policy. At a ready booth, the front-first option checks
   positions 1–3 for a fitting party of size 3–6, looks farther back for a
   fitting size 4–6, then takes the earliest fitting party of any size.
   Queue-wide priority looks anywhere for size 3–6 before falling back.
   The safeguard prioritizes a fitting small party at four compatible bypasses
   or 25 minutes of eligible waiting, then applies queue-wide priority.
4. Accepted calls seat parties and schedule departures. Missed calls release
   the offer and may schedule a return. Departures add dirty resources and
   cleaners schedule completions. Event handlers ignore stale events. Continue
   at the same timestamp until the events and dispatch settle.
5. Count new admissions before minute 240, including seated carry-in waiters
   and excluding diners already seated at startup. Follow admitted and carry-in
   parties through events at minute 330. Report newly eligible parties' waiting
   conditional on seating and partition unseated parties into withdrawal,
   administrative expiry and unfinished live tickets. Use no warm-up deletion.

## Matched comparisons

The current report uses 160 independent evenings per setting, four policies
and ten settings. The simulator matches each policy on the same party-level
arrivals, service and patience draws. Headline intervals use paired differences
with the approximate 95% multiplier 1.96. The earlier study without
abandonment used paired Student-t intervals.

Front-first priority seats **6.16 more people** [5.17, 7.14] per baseline
evening and raises small-party abandonment by **2.51 percentage points**
[1.96, 3.06] versus earliest-compatible seating. Seated small parties wait
2.15 minutes longer [1.73, 2.57]. Under the Japanese booking profile, the
abandonment penalty is 3.65 percentage points [3.12, 4.19]. With 20% higher
demand, front-first priority seats 2.34 more people [1.46, 3.21] and reduces
small-party abandonment by 1.11 percentage points [0.68, 1.54] versus queue-wide
priority.

Keep earliest-compatible seating when the service tolerance would rule out
the modeled abandonment increase. Consider the small-party safeguard when
fewer walkaways matter enough to trade away admissions. These comparisons
give a basis for designing a measured branch trial. The finite scenario grid
leaves continuous switching thresholds and a branch-specific service tolerance
undetermined.
