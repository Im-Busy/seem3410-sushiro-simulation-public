"""Tests for call timeouts, return windows, tie-breaking, and event batching."""

import copy
import itertools
import math
import unittest

from v2_support import config, occupant, party
from v2_simulation_support import simulate
from src.schema import Channel, EventPriority, PartyStatus, ResourceState

ALLOWANCE = 5.0 / 60.0


class TestV2CallLifecycle(unittest.TestCase):
    def test_exact_five_seconds_accepts_despite_competing_timeout_and_stale_token(self):
        injected = []
        def inject(sim, at, priority, name, payload):
            if name == "CALL_ACCEPT_SEAT" and payload["party_id"] == 1 and not injected:
                injected.append(payload["call_token"])
                sim.schedule(at, EventPriority.CALL_TIMEOUT, "CALL_TIMEOUT", **payload)
                stale = dict(payload, call_token=payload["call_token"] + 999)
                sim.schedule(at + 1.0, EventPriority.CALL_TIMEOUT, "CALL_TIMEOUT", **stale)
                sim.schedule(at + 1.0, EventPriority.CALL_ACCEPT_SEAT,
                             "CALL_ACCEPT_SEAT", **stale)
        original = party(1, call1_resp_delay=ALLOWANCE)
        pristine = copy.deepcopy(original)
        sim, out = simulate([original], inject=inject)
        p = sim.parties_by_id[1]
        self.assertEqual(p.seat_time, ALLOWANCE)
        self.assertEqual(p.skip_count, 0)
        self.assertEqual(p.call_count, 1)
        self.assertEqual(p.status, PartyStatus.COMPLETED)
        self.assertEqual(original, pristine)
        self.assertEqual(out.skip_events_count, 0)

    def test_next_float_after_five_seconds_misses_and_releases_at_five_seconds(self):
        late = math.nextafter(ALLOWANCE, math.inf)
        sim, out = simulate([
            party(1, call1_resp_delay=late),
            party(2, at=0.01, raw_dining_duration=1.0),
        ])
        skipped, next_p = sim.parties_by_id[1], sim.parties_by_id[2]
        self.assertEqual(skipped.skip_time, ALLOWANCE)
        self.assertEqual(next_p.first_call_time, ALLOWANCE)
        self.assertEqual(next_p.seat_time, ALLOWANCE)
        self.assertEqual(skipped.expiry_deadline, 30.0)
        self.assertEqual(skipped.expired_time, 30.0)
        self.assertEqual(out.skipped_parties_count, 1)
        self.assertEqual(out.skip_events_count, 1)

    def test_return_just_before_deadline_vs_exact_deadline(self):
        for ret_at, should_seat in ((math.nextafter(30.0, -math.inf), True),
                                     (30.0, False), (30.01, False)):
            with self.subTest(return_time=ret_at):
                def inject(sim, at, priority, name, payload):
                    if name == "CALL_TIMEOUT" and payload["party_id"] == 1:
                        sim.schedule(ret_at, EventPriority.PARTY_RETURN_NOTIFY,
                                     "PARTY_RETURN_NOTIFY", **payload)
                sim, out = simulate([party(1, will_respond_call1=False)], inject=inject)
                p = sim.parties_by_id[1]
                self.assertEqual(p.expiry_deadline, 30.0)
                self.assertEqual(p.return_count, int(should_seat))
                self.assertEqual(p.seat_time is not None, should_seat)
                self.assertEqual(p.status, PartyStatus.COMPLETED if should_seat
                                 else PartyStatus.EXPIRED)

    def test_return_restores_original_order_and_survives_active_expiry(self):
        missed = party(1, at=5.0, will_respond_call1=False,
                       will_return_if_skipped=True, return_delay_after_skip=10.0,
                       raw_dining_duration=15.0)
        older = party(2, at=12.0, channel=Channel.RESERVATION,
                      rank_time=-500.0, slot_time=12.0, raw_dining_duration=15.0)
        bridge = party(3, at=5.02, raw_dining_duration=15.0)
        newer = party(4, at=14.0, raw_dining_duration=15.0)
        sim, out = simulate([newer, missed, bridge, older])
        p, old, new = (sim.parties_by_id[i] for i in (1, 2, 4))
        self.assertEqual(p.rank_key, missed.rank_key)
        self.assertEqual(p.checkin_time, 5.0)
        self.assertEqual(p.eligible_time, 5.0)
        self.assertEqual(p.first_call_time, 5.0)
        self.assertEqual(p.expiry_deadline, 35.0)
        self.assertLess(old.seat_time, p.seat_time)
        self.assertLess(p.seat_time, new.seat_time)
        self.assertGreater(p.seat_time, 35.0)
        self.assertEqual(p.return_count, 1)
        self.assertIsNone(p.expired_time)

    def test_stale_expiry_for_called_seated_and_completed(self):
        # Timely return at1; recall at29.95 remains pending at deadline30.
        # The synthetic bridge occupies the only booth until27.95 and
        # cleaning lasts2, so recall acceptance is30.0 exactly.
        for dine, release in ((10.0, 29.95), (40.0, 5.0), (1.0, 5.0)):
            with self.subTest(dining=dine, recall=release):
                p = party(1, will_respond_call1=False, will_return_if_skipped=True,
                          return_delay_after_skip=1.0 - ALLOWANCE,
                          recall_resp_delay=0.05, raw_dining_duration=dine)
                # P2 is first offered only after the miss; its cleaning endpoint
                # fixes recall time independently of the returned party.
                bridge_dining = release - ALLOWANCE - 2.0
                bridge = party(2, at=0.01, raw_dining_duration=bridge_dining)
                sim, out = simulate([p, bridge])
                result = sim.parties_by_id[1]
                self.assertAlmostEqual(result.last_call_time, release, places=10)
                self.assertIsNotNone(result.seat_time)
                self.assertEqual(result.status, PartyStatus.COMPLETED)
                self.assertIsNone(result.expired_time)
                self.assertEqual(result.expiry_deadline, 30.0)

    def test_repeated_misses_no_second_automatic_return_and_old_tokens_noop(self):
        first_token = []
        def inject(sim, at, priority, name, payload):
            if name != "CALL_TIMEOUT" or payload["party_id"] != 1:
                return
            if not first_token:
                first_token.append(payload["call_token"])
                bad = dict(payload, call_token=payload["call_token"] + 1000)
                sim.schedule(0.5, EventPriority.PARTY_RETURN_NOTIFY,
                             "PARTY_RETURN_NOTIFY", **bad)
            else:
                old = dict(party_id=1, call_token=first_token[0])
                sim.schedule(at + 1.0, EventPriority.PARTY_RETURN_NOTIFY,
                             "PARTY_RETURN_NOTIFY", **old)
                sim.schedule(at + 1.5, EventPriority.CALL_ACCEPT_SEAT,
                             "CALL_ACCEPT_SEAT", **old)
        p = party(1, will_respond_call1=False, will_respond_recall=False,
                  will_return_if_skipped=True, return_delay_after_skip=1.0)
        sim, out = simulate([p], inject=inject)
        result = sim.parties_by_id[1]
        self.assertEqual((result.call_count, result.skip_count, result.return_count),
                         (2, 2, 1))
        self.assertEqual(result.expired_time, 30.0)
        self.assertEqual((out.skipped_parties_count, out.returned_parties_count), (1, 1))
        self.assertEqual((out.skip_events_count, out.return_events_count), (2, 1))

    def test_duplicate_notification_and_current_episode_explicit_second_return(self):
        tokens = []
        def inject(sim, at, priority, name, payload):
            if name != "CALL_TIMEOUT" or payload["party_id"] != 1:
                return
            tokens.append(payload["call_token"])
            if len(tokens) <= 2:
                for unused in range(2):
                    sim.schedule(at + 1.0, EventPriority.PARTY_RETURN_NOTIFY,
                                 "PARTY_RETURN_NOTIFY", **payload)
        p = party(1, will_respond_call1=False, will_respond_recall=False)
        sim, out = simulate([p], inject=inject)
        result = sim.parties_by_id[1]
        self.assertEqual((result.call_count, result.skip_count, result.return_count),
                         (3, 3, 2))
        self.assertEqual(len(set(tokens)), 3)
        self.assertEqual(out.returned_parties_count, 1)
        self.assertEqual(out.return_events_count, 2)

    def test_recall_miss_after_original_deadline_records_actual_late_expiry(self):
        p = party(1, will_respond_call1=False, will_respond_recall=False,
                  will_return_if_skipped=True, return_delay_after_skip=1.0)
        bridge = party(2, at=0.01, raw_dining_duration=40.0)
        sim, out = simulate([p, bridge])
        result = sim.parties_by_id[1]
        expected_recall = ALLOWANCE + 40.0 + 2.0
        self.assertEqual(result.expiry_deadline, 30.0)
        self.assertAlmostEqual(result.last_call_time, expected_recall)
        self.assertAlmostEqual(result.expired_time, expected_recall + ALLOWANCE)
        self.assertEqual(result.skip_count, 2)
        expected_exposure = ((expected_recall + ALLOWANCE) + (ALLOWANCE - 0.01)) / 2
        self.assertAlmostEqual(out.all_cohort_elig_delay_min, expected_exposure)

    def test_existing_cohort_return_after_close_and_exact_close_admission_exclusion(self):
        p = party(1, at=239.0, will_respond_call1=False,
                  will_return_if_skipped=True, return_delay_after_skip=2.0)
        sim, out = simulate([p, party(2, at=240.0), party(3, at=241.0)])
        result = sim.parties_by_id[1]
        self.assertAlmostEqual(result.seat_time, 241.0 + ALLOWANCE)
        self.assertEqual(result.expiry_deadline, 269.0)
        self.assertEqual(out.eval_cohort_parties, 1)
        self.assertEqual((out.parties_seated_close, out.parties_seated_drain), (0, 1))
        self.assertEqual(out.unfinished_at_close_count, 1)
        for pid in (2, 3):
            self.assertIsNone(sim.parties_by_id[pid].eligible_time)
            self.assertIsNone(sim.parties_by_id[pid].first_call_time)


class TestV2RankAdministrativeBatching(unittest.TestCase):
    def test_rank_channel_and_id_ties_do_not_depend_on_input_order(self):
        for order in itertools.permutations((1, 2, 3)):
            records = {
                1: party(1, 4, at=0.0, rank_time=-1.0),
                2: party(2, 4, at=0.0, channel=Channel.RESERVATION,
                         slot_time=0.0, rank_time=-1.0),
                3: party(3, 4, at=0.0, channel=Channel.RESERVATION,
                         slot_time=0.0, rank_time=-1.0),
            }
            sim, out = simulate([records[i] for i in order])
            seated = sorted((p.seat_time, p.party_id) for p in sim.parties_by_id.values())
            self.assertEqual([pid for at, pid in seated], [2, 3, 1])
            for pid, original in records.items():
                self.assertEqual(sim.parties_by_id[pid].rank_key, original.rank_key)

    def test_slot_checkin_and_rank_remain_distinct(self):
        later = party(1, at=1.0, channel=Channel.RESERVATION, rank_time=-100.0,
                      slot_time=20.0)
        earlier = party(2, at=5.0, channel=Channel.RESERVATION, rank_time=-50.0,
                        slot_time=5.0)
        walk = party(3, at=2.0)
        sim, out = simulate([later, earlier, walk],
                            initial=[occupant(90, ("B4_01",), 8.0)])
        self.assertEqual(sim.parties_by_id[2].seat_time, 10.0)
        self.assertEqual(sim.parties_by_id[1].seat_time, 22.0)
        self.assertEqual(sim.parties_by_id[3].seat_time, 34.0)
        self.assertEqual(sim.parties_by_id[1].eligible_time, 20.0)
        self.assertEqual(sim.parties_by_id[1].checkin_time, 1.0)

    def test_cutoff_exact_late_none_and_close_are_administrative(self):
        records = [
            party(1, at=40.0, channel=Channel.RESERVATION,
                  rank_time=-100.0, slot_time=10.0),
            party(2, at=math.nextafter(40.0, math.inf), channel=Channel.RESERVATION,
                  rank_time=-100.0, slot_time=10.0),
            party(3, at=0.0, checkin_time=None, channel=Channel.RESERVATION,
                  rank_time=-100.0, slot_time=10.0),
            party(4, at=240.0, channel=Channel.RESERVATION,
                  rank_time=-100.0, slot_time=220.0),
        ]
        sim, out = simulate(records)
        self.assertEqual(sim.parties_by_id[1].seat_time, 40.0)
        self.assertEqual(out.eval_cohort_parties, 1)
        self.assertEqual(out.noshow_parties_count, 3)
        self.assertEqual(out.booked_reservation_parties, 4)
        self.assertAlmostEqual(out.mean_res_booking_lead_min, 162.5)
        self.assertEqual(out.mean_wait_checkin_min, 0.0)
        self.assertEqual(out.expired_parties_count, 0)
        for pid in (2, 3, 4):
            p = sim.parties_by_id[pid]
            self.assertEqual(p.status, PartyStatus.NO_SHOW_UNARRIVED)
            self.assertIsNone(p.eligible_time)
            self.assertIsNone(p.first_call_time)
            self.assertEqual(p.call_count, 0)
        with self.assertRaises(ValueError):
            simulate([party(7, checkin_time=None)])

    def test_same_time_cleaning_checkin_slot_and_return_batch(self):
        # B4 cleans 8..10. At10 a due-slot party (rank -100), an
        # arriving reservation (rank -50), and a returning walk-in (rank0)
        # compete. All state changes must precede allocation.
        allocations = []
        for order in itertools.permutations((1, 2, 3, 4)):
            skipped = party(1, at=0.0, will_respond_call1=False,
                            will_return_if_skipped=True,
                            return_delay_after_skip=10.0 - ALLOWANCE)
            bridge = party(2, at=0.01, raw_dining_duration=8.0 - ALLOWANCE)
            due = party(3, at=1.0, channel=Channel.RESERVATION,
                        rank_time=-100.0, slot_time=10.0)
            arriving = party(4, at=10.0, channel=Channel.RESERVATION,
                             rank_time=-50.0, slot_time=10.0)
            lookup = {p.party_id: p for p in (skipped, bridge, due, arriving)}
            sim, out = simulate([lookup[i] for i in order])
            ids = (3, 4, 1)
            times = tuple(sim.parties_by_id[i].seat_time for i in ids)
            self.assertEqual(times, (10.0, 22.0, 34.0))
            allocations.append(times)
        self.assertEqual(len(set(allocations)), 1)

    def test_simultaneous_turnovers_use_canonical_task_fifo(self):
        # Initial assignment enumeration deliberately reverses the resource ID.
        for reverse in (False, True):
            initial = [occupant(90, ("B4_01",), 10.0),
                       occupant(91, ("B4_02",), 10.0)]
            if reverse:
                initial.reverse()
            sim, out = simulate([party(1, at=10.0), party(2, at=10.0)],
                                cfg=config(num_booths_4=2), initial=initial)
            self.assertEqual(sim.parties_by_id[1].assigned_resources, ("B4_01",))
            self.assertEqual(sim.parties_by_id[1].seat_time, 12.0)
            self.assertEqual(sim.parties_by_id[2].assigned_resources, ("B4_02",))
            self.assertEqual(sim.parties_by_id[2].seat_time, 14.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
