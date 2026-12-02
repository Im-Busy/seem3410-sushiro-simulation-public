"""Helper simulator subclass that records scheduled events and dispatches."""

import copy

from v2_support import config
from src.simulator import SushiroSimulator


class RecordingSimulator(SushiroSimulator):
    """Inject events with schedule(); record state after settled dispatches."""

    def __init__(self, *args, inject=None, before_dispatch=None, **kwargs):
        self.scheduled = []
        self.dispatch_observations = []
        self.inject = inject
        self.before_dispatch = before_dispatch
        super().__init__(*args, **kwargs)

    def schedule(self, event_time, priority, event_name, **payload):
        self.scheduled.append((event_time, event_name, copy.deepcopy(payload)))
        super().schedule(event_time, priority, event_name, **payload)
        if self.inject is not None:
            self.inject(self, event_time, priority, event_name, payload)

    def dispatch_seating(self):
        if self.before_dispatch is not None:
            self.before_dispatch(self)
        super().dispatch_seating()
        self.dispatch_observations.append((
            self.now, copy.deepcopy(self.resources_by_id),
            copy.deepcopy(self.parties_by_id),
        ))


def simulate(parties, *, cfg=None, initial=(), cleaners=1, cls=RecordingSimulator, **kw):
    sim = cls(config() if cfg is None else cfg, list(parties), list(initial),
              cleaners, record_trace=True, **kw)
    return sim, sim.run()
