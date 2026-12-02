"""Small-party patience inputs and binned queue-length tracking."""

from dataclasses import replace
import math

import numpy as np

from src.simulator import SushiroSimulator


PATIENCE_STREAM = 107


def with_small_party_patience(parties, new_eligible_ids, *, mean_min, seed, rep_id):
    """Attach a single eligible-wait deadline to each new size 1-2 party."""
    if not math.isfinite(mean_min) or mean_min <= 0:
        raise ValueError("Mean patience must be positive and finite")
    if any(p.withdrawal_time is not None for p in parties):
        raise ValueError("Patience requires a tape without withdrawal deadlines")
    result = []
    for party in parties:
        if party.party_id in new_eligible_ids and 1 <= party.party_size <= 2:
            origin = max(party.checkin_time, party.slot_time or 0.0)
            key = [seed, rep_id, PATIENCE_STREAM, party.party_id]
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(key)))
            deadline = origin + float(rng.exponential(scale=mean_min))
            # A deadline must follow eligibility even if the draw rounds to zero.
            deadline = max(deadline, math.nextafter(origin, math.inf))
            party = replace(party, withdrawal_time=deadline)
        result.append(party)
    return result


class QueueBinSimulator(SushiroSimulator):
    """Record active queue length by fixed time bins during simulation."""

    def __init__(self, *args, queue_bin_min, **kwargs):
        super().__init__(*args, **kwargs)
        if queue_bin_min <= 0 or self.config.horizon_close_min % queue_bin_min:
            raise ValueError("Queue bins must divide the measurement window")
        self.queue_bin_min = queue_bin_min
        self.queue_bin_areas = [0.0] * int(self.config.horizon_close_min / queue_bin_min)

    def _accumulate_areas_up_to(self, target_time):
        start, area_before = self.last_area_time, self.active_queue_area_min
        super()._accumulate_areas_up_to(target_time)
        end = self.last_area_time
        if start < end:
            depth = (self.active_queue_area_min - area_before) / (end - start)
            while start < end:
                bin_index = int(start // self.queue_bin_min)
                stop = min(end, (bin_index + 1) * self.queue_bin_min)
                self.queue_bin_areas[bin_index] += depth * (stop - start)
                start = stop
