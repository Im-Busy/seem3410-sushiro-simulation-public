"""Unit tests for small-party patience deadlines and queue-bin tracking."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

project = Path(__file__).resolve().parents[1]
model_dir = project / "06_Model" if (project / "06_Model").is_dir() else project
sys.path[:0] = [str(model_dir), str(model_dir / "tests")]
from v2_support import assert_accounting, config, occupant, party
from expansion_model import QueueBinSimulator, with_small_party_patience
from src.schema import Channel, PartyStatus
from src.simulator import SushiroSimulator


class CourseExpansionModelTests(unittest.TestCase):
    def test_patience_is_keyed_by_replication_and_party_from_eligibility(self):
        early_reservation = party(1, 2, at=12, channel=Channel.RESERVATION, slot_time=20)
        tape = [early_reservation, party(2, 1, at=22), party(3, 3, at=24),
                party(4, 2, at=-2, is_initial_waiter=True)]

        def deadlines(records, mean=90.0, rep=7):
            return {p.party_id: p.withdrawal_time for p in with_small_party_patience(
                records, {1, 2, 3}, mean_min=mean, seed=101, rep_id=rep)}

        actual = deadlines(tape)
        self.assertEqual(actual, deadlines(tape[::-1]))
        self.assertTrue(all(p.withdrawal_time is None for p in tape))
        self.assertIsNone(actual[3])
        self.assertIsNone(actual[4])
        for pid, eligibility in ((1, 20), (2, 22)):
            self.assertGreater(actual[pid], eligibility)
            self.assertNotEqual(actual[pid], deadlines(tape, rep=8)[pid])
            self.assertAlmostEqual(actual[pid] - eligibility, 2 * (deadlines(tape, mean=45)[pid] - eligibility))
        with self.assertRaises(ValueError):
            with_small_party_patience(tape, {1}, mean_min=0, seed=101, rep_id=7)

    def test_withdrawal_releases_offer_but_acceptance_wins_an_exact_tie(self):
        sim = SushiroSimulator(config(), [
            party(1, 2, call1_resp_delay=0.05, withdrawal_time=0.035),
            party(2, 2, call1_resp_delay=0.04, withdrawal_time=0.035 + 0.04),
        ], [], 1)
        out = sim.run()
        self.assertEqual(sim.parties_by_id[1].status, PartyStatus.WITHDRAWN)
        self.assertEqual(sim.parties_by_id[1].assigned_resources, ())
        self.assertEqual(sim.parties_by_id[2].seat_time, 0.035 + 0.04)
        self.assertEqual(out.class_outcome_counts["SIZE_1_2"]["withdrawn_drain"], 1)
        assert_accounting(self, sim, out)

    def test_skipped_abandonment_cancels_return_but_expiry_remains_distinct(self):
        sim = SushiroSimulator(config(num_booths_4=2), [
            party(1, 2, will_respond_call1=False, will_return_if_skipped=True,
                  return_delay_after_skip=11, withdrawal_time=10),
            party(2, 2, will_respond_call1=False, withdrawal_time=31),
        ], [], 1)
        out = sim.run()
        self.assertEqual(sim.parties_by_id[1].status, PartyStatus.WITHDRAWN)
        self.assertEqual(sim.parties_by_id[1].return_count, 0)
        self.assertEqual(sim.parties_by_id[2].status, PartyStatus.EXPIRED)
        self.assertEqual((out.expired_parties_count, out.withdrawn_parties_count), (1, 1))
        assert_accounting(self, sim, out)

    def test_close_snapshot_and_follow_up_boundaries(self):
        sim = SushiroSimulator(config(), [
            party(1, 2, at=239.0, withdrawal_time=240.0),
            party(2, 2, at=239.5, withdrawal_time=330.0),
            party(3, 2, at=239.75, withdrawal_time=331.0),
        ], [occupant(4, ("B4_01",), residual=15)], 0)
        out = sim.run()
        self.assertEqual(out.unfinished_at_close_count, 3)
        self.assertEqual(out.unfinished_at_drain_count, 1)
        self.assertEqual(out.withdrawn_parties_count, 2)
        self.assertEqual(sim.parties_by_id[2].withdraw_time, 330.0)
        assert_accounting(self, sim, out)

    def test_queue_area_splits_a_state_interval_without_new_events(self):
        cfg = replace(config(), horizon_close_min=45, horizon_drain_min=45)
        arrivals = [party(1, at=5), party(2, at=10)]
        seated = [occupant(3, ("B4_01",), residual=17)]
        sim = QueueBinSimulator(cfg, arrivals, seated, 1, queue_bin_min=15, record_trace=True)
        original = SushiroSimulator(cfg, arrivals, seated, 1, record_trace=True).run()
        out = sim.run()
        self.assertEqual(sim.queue_bin_areas, [15, 19, 1])
        self.assertEqual(out.time_avg_active_queue_len, 35 / 45)
        self.assertEqual(out.trace_events, original.trace_events)


if __name__ == "__main__":
    unittest.main()
