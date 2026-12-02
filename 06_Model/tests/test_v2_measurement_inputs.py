"""Tests for horizon snapshots, wait metrics, and input tape generation."""

import copy
import math
import unittest
from dataclasses import replace

from independent_oracles import TRACE_AREAS
from v2_support import (
    AREA_FIELDS, assert_accounting, complete_tape, config, exogenous_record,
    occupant, party,
)
from src.generators import build_layout_resources, generate_replication_inputs
from src.schema import Channel, PartyStatus


def simulate(*args, **kwargs):
    from v2_simulation_support import simulate as run_fixture
    return run_fixture(*args, **kwargs)


class TestV2Measurement(unittest.TestCase):
    def test_pre_event_close_snapshot_exact_close_seating_followup_only(self):
        sim, out = simulate([
            party(1, at=178.0, raw_dining_duration=60.0),
            party(2, at=200.0),
            party(3, at=240.0),
            party(4, at=241.0),
            party(5, at=239.0, channel=Channel.RESERVATION,
                  rank_time=-100.0, slot_time=240.0),
        ])
        self.assertEqual(sim.parties_by_id[2].seat_time, 240.0)
        self.assertEqual(out.eval_cohort_parties, 2)
        self.assertEqual((out.parties_seated_close, out.parties_seated_drain), (1, 2))
        self.assertEqual((out.cohort_parties_seated_close, out.unfinished_at_close_count),
                         (1, 1))
        self.assertEqual(out.status_counts_at_close[PartyStatus.ACTIVE_ELIGIBLE.value], 1)
        self.assertEqual(out.status_counts_at_close[PartyStatus.COMPLETED.value], 1)
        for pid in (3, 4, 5):
            self.assertIsNone(sim.parties_by_id[pid].eligible_time)
            self.assertIsNone(sim.parties_by_id[pid].seat_time)
        self.assertEqual(out.occupied_person_seat_min, 240.0)
        self.assertEqual(out.cleaning_seat_min, 8.0)
        self.assertEqual(out.ready_idle_seat_min, 712.0)
        self.assertEqual(out.mean_wait_checkin_min, 20.0)
        assert_accounting(self, sim, out)

    def test_process_full_drain_timestamp_including_zero_delay_seating(self):
        # P1 departs299, its cleaning ends330. P2's offer and immediate
        # acceptance at330 must run before end; departure335 remains unprocessed.
        sim, out = simulate([
            party(1, at=239.0, raw_dining_duration=60.0),
            party(2, at=239.0, raw_dining_duration=5.0),
        ], cfg=config(clean_mean_booth4_min=31.0))
        self.assertEqual(sim.parties_by_id[2].seat_time, 330.0)
        self.assertEqual(sim.parties_by_id[2].status, PartyStatus.SEATED)
        self.assertIsNone(sim.parties_by_id[2].depart_time)
        self.assertEqual((out.parties_seated_close, out.parties_seated_drain), (1, 2))
        self.assertEqual((out.unfinished_at_close_count, out.unfinished_at_drain_count),
                         (1, 0))
        self.assertEqual((out.seated_in_service_at_close_count,
                          out.seated_in_service_at_drain_count), (1, 1))
        assert_accounting(self, sim, out)

    def test_carry_waiters_initial_diners_and_new_cohort_are_separate(self):
        carry = party(90, 1, at=-10.0, is_initial_waiter=True)
        initial = [occupant(99, ("B4_02",), 5.0, size=2, start=-15.0)]
        sim, out = simulate([carry, party(1)], initial=initial,
                            cfg=config(num_booths_4=2))
        self.assertEqual(sim.parties_by_id[90].seat_time, 0.0)
        self.assertEqual(sim.parties_by_id[1].seat_time, 7.0)
        self.assertEqual(sim.initial_parties[0].seat_time, -15.0)
        self.assertEqual(out.initial_state_counts, {
            "occupant_parties": 1, "occupant_persons": 2,
            "waiting_parties": 1, "waiting_persons": 1,
        })
        self.assertEqual((out.eval_cohort_parties, out.eval_cohort_persons), (1, 4))
        self.assertEqual((out.parties_seated_close, out.persons_served_close), (2, 5))
        self.assertEqual((out.cohort_parties_seated_close,
                          out.initial_waiter_parties_seated_close), (1, 1))
        self.assertEqual(out.mean_wait_checkin_min, 7.0)
        self.assertEqual(out.initial_waiter_wait_metrics, {
            "mean_wait_checkin_min": 10.0, "mean_wait_elig_seated_min": 10.0,
            "terminal_exposure_min": 0.0, "restricted_elig_delay_min": 0.0,
        })
        self.assertTrue(all(at >= 0 for at, name, data in sim.scheduled))
        assert_accounting(self, sim, out)

    def test_terminal_exit_exposure_and_restricted_delay_four_outcome_handcase(self):
        sim, out = simulate([
            party(1, raw_dining_duration=60.0),
            party(2, will_respond_call1=False),
            party(3, 12, withdrawal_time=10.0),
            party(4, 12),
        ], cfg=config(num_booths_4=2))
        self.assertEqual(sim.parties_by_id[1].seat_time, 0.0)
        self.assertEqual(sim.parties_by_id[2].expired_time, 30.0)
        self.assertEqual(sim.parties_by_id[3].withdraw_time, 10.0)
        self.assertEqual(sim.parties_by_id[4].status, PartyStatus.ACTIVE_ELIGIBLE)
        self.assertEqual(out.all_cohort_elig_delay_min, 92.5)
        self.assertEqual(out.restricted_elig_delay_min, 247.5)
        self.assertEqual((out.expired_parties_count, out.withdrawn_parties_count,
                          out.unfinished_at_drain_count), (1, 1, 1))
        all_group = out.class_outcome_counts["ALL"]
        self.assertEqual((all_group["seated_drain"], all_group["expired_drain"],
                          all_group["withdrawn_drain"], all_group["unfinished_drain"]),
                         (1, 1, 1, 1))
        assert_accounting(self, sim, out)

    def test_empty_cohort_strata_and_zero_booth_denominators_are_nan(self):
        sim, out = simulate([])
        for name in (
            "mean_wait_checkin_min", "p50_wait_checkin_min", "p90_wait_checkin_min",
            "mean_wait_elig_seated_min", "all_cohort_elig_delay_min",
            "restricted_elig_delay_min", "mean_wait_size_1_2_min",
            "p90_wait_size_1_2_min", "mean_wait_size_3_4_min",
            "p90_wait_size_3_4_min", "mean_wait_size_5_6_min",
            "p90_wait_size_5_6_min", "mean_wait_size_7_12_min",
            "mean_wait_walkin_min", "mean_wait_reservation_min",
            "mean_res_post_elig_delay_min", "mean_res_booking_lead_min",
            "fraction_hit_60m_cap", "booth_spare_ratio_when_occupied",
        ):
            with self.subTest(metric=name):
                self.assertTrue(math.isnan(getattr(out, name)))
        self.assertEqual(out.eval_cohort_parties, 0)
        self.assertTrue(all(math.isnan(v) for v in out.initial_waiter_wait_metrics.values()))
        assert_accounting(self, sim, out)

    def test_exact_trace_old_state_areas_fragmentation_and_linear_percentiles(self):
        sim, out = simulate([
            party(1, 3, raw_dining_duration=20.0, call1_resp_delay=1.0 / 24.0),
            party(2, 1, at=5.0, raw_dining_duration=10.0),
            party(3, 1, at=10.0, raw_dining_duration=10.0),
        ], cfg=config(counter_bars=(2,), clean_mean_booth4_min=4.0,
                      horizon_close_min=50.0, horizon_drain_min=60.0),
            cleaners=2)
        for name, expected in TRACE_AREAS.items():
            with self.subTest(area=name):
                self.assertAlmostEqual(getattr(out, name), float(expected), places=9)
        self.assertEqual(out.booth_spare_ratio_when_occupied, 0.25)
        self.assertAlmostEqual(out.mean_wait_checkin_min, 1.0 / 72.0)
        self.assertEqual(out.p50_wait_checkin_min, 0.0)
        self.assertAlmostEqual(out.p90_wait_checkin_min, 1.0 / 30.0)
        self.assertAlmostEqual(sim.parties_by_id[1].seat_time, 1.0 / 24.0)
        self.assertAlmostEqual(sim.parties_by_id[1].depart_time, 481.0 / 24.0)
        self.assertEqual(sim.parties_by_id[2].depart_time, 15.0)
        self.assertEqual(sim.parties_by_id[3].depart_time, 20.0)
        observed_accepts = [(e["party_id"], e["time"]) for e in out.trace_events
                            if e["event"] == "CALL_ACCEPT_SEAT"]
        self.assertEqual([pid for pid, at in observed_accepts], [1, 2, 3])
        self.assertAlmostEqual(observed_accepts[0][1], 1.0 / 24.0, places=5)
        assert_accounting(self, sim, out)

    def test_counter_holes_and_two_seat_run_different_fragmentation_thresholds(self):
        sim, out = simulate([], cfg=config(num_booths_4=0, counter_bars=(3, 2),
                                          horizon_close_min=20.0,
                                          horizon_drain_min=30.0),
                            initial=[occupant(90, ("C_02",), 10.0, size=1)])
        # BAR_A has two singletons until12 ->24 at each threshold.
        # BAR_B's ready run length2 adds40 to threshold3 only.
        self.assertEqual(out.counter_fragmentation_seat_min_2, 24.0)
        self.assertEqual(out.counter_fragmentation_seat_min_3, 64.0)
        self.assertTrue(math.isnan(out.booth_spare_ratio_when_occupied))
        assert_accounting(self, sim, out)


class TestV2Inputs(unittest.TestCase):
    def modest_config(self, **overrides):
        args = dict(initial_state_mode="warm_evening_start", num_booths_4=8,
                    num_booths_6=2, counter_bars=(6, 6),
                    walkin_rates_per_min=(0.03, 0.04, 0.02),
                    reservation_Slot_means=(0.2, 0.4, 0.1))
        args.update(overrides)
        return config(**args)

    def test_full_records_initial_state_residuals_and_staff_match_across_policies(self):
        cfg = self.modest_config(cleaner_absent_prob=0.3, incident_prob=0.4)
        tapes = [generate_replication_inputs(replace(cfg, policy_id=policy), 7)
                 for policy in ("FCFS_COMPAT", "BOOTH_VARIANT_A", "BOOTH_VARIANT_B",
                                "BOOTH_SAFEGUARD_FAIRNESS")]
        baseline = complete_tape(tapes[0])
        for tape in tapes[1:]:
            self.assertEqual(complete_tape(tape), baseline)
        self.assertNotEqual(complete_tape(generate_replication_inputs(cfg, 8)), baseline)

    def test_warm_and_empty_identical_future_ids_and_all_attributes(self):
        cfg = self.modest_config()
        warm = generate_replication_inputs(cfg, 3)
        empty = generate_replication_inputs(replace(cfg, initial_state_mode="empty_start"), 3)
        future_w = [exogenous_record(p) for p in warm[0] if not p.is_initial_waiter]
        future_e = [exogenous_record(p) for p in empty[0]]
        self.assertTrue(future_w)
        self.assertEqual(future_w, future_e)
        self.assertEqual(warm[2], empty[2])
        future_ids = {p["party_id"] for p in future_w}
        boundary_ids = {p.party_id for p in warm[0] if p.is_initial_waiter}
        boundary_ids.update(p.party_id for p, ids, residual in warm[1])
        self.assertTrue(boundary_ids)
        self.assertGreater(min(boundary_ids), max(future_ids))
        self.assertEqual(empty[1], [])

    def test_generated_warm_residual_origins_and_layout_are_coherent(self):
        cfg = self.modest_config()
        parties, seated, staff = generate_replication_inputs(cfg, 2)
        used = set()
        resources, specs = build_layout_resources(cfg)
        by_id = {r.resource_id: r for r in resources}
        ids = [p.party_id for p in parties] + [p.party_id for p, r, d in seated]
        self.assertEqual(len(ids), len(set(ids)))
        for p, assigned, remaining in seated:
            self.assertTrue(p.is_initial_occupant)
            self.assertTrue(0.0 < remaining <= p.capped_dining_duration <= 60.0)
            self.assertAlmostEqual(p.seat_time + p.capped_dining_duration, remaining)
            self.assertLessEqual(p.checkin_time, p.seat_time)
            self.assertLessEqual(p.rank_time, p.seat_time)
            self.assertTrue(used.isdisjoint(assigned))
            self.assertTrue(set(assigned) <= set(by_id))
            self.assertGreaterEqual(sum(by_id[rid].capacity for rid in assigned), p.party_size)
            used.update(assigned)
        waiters = [p for p in parties if p.is_initial_waiter]
        self.assertTrue(waiters)
        self.assertTrue(all(p.checkin_time < 0.0 for p in waiters))

    def test_s6_transform_preserves_physical_draws_staff_and_no_show_ledger(self):
        cfg = self.modest_config(reservation_Slot_means=(1.5, 1.5, 1.5),
                                 reservation_noshow_prob=0.3)
        ordinary = generate_replication_inputs(cfg, 4)
        s6 = generate_replication_inputs(replace(cfg, channel_transform="WALKIN_ONLY"), 4)
        self.assertEqual(ordinary[2], s6[2])
        self.assertEqual([p.party_id for p in ordinary[0]], [p.party_id for p in s6[0]])
        by_id = {p.party_id: p for p in s6[0]}
        relabelled = administrative = 0
        for p in ordinary[0]:
            q = by_id[p.party_id]
            before, after = exogenous_record(p), exogenous_record(q)
            if p.checkin_time is not None:
                self.assertEqual(q.channel, Channel.WALK_IN)
                self.assertEqual(q.rank_time, p.checkin_time)
                self.assertIsNone(q.slot_time)
                relabelled += int(p.channel == Channel.RESERVATION)
                for key in ("channel", "rank_time", "slot_time"):
                    before.pop(key)
                    after.pop(key)
            else:
                self.assertEqual(q.channel, Channel.RESERVATION)
                administrative += 1
            self.assertEqual(before, after)
        self.assertGreater(relabelled, 0)
        self.assertGreater(administrative, 0)
        self.assertEqual([(p.party_id, r, d) for p, r, d in ordinary[1]],
                         [(p.party_id, r, d) for p, r, d in s6[1]])
        for (p, r, d), (q, s, e) in zip(ordinary[1], s6[1]):
            before, after = exogenous_record(p), exogenous_record(q)
            for key in ("channel", "rank_time", "slot_time"):
                before.pop(key)
                after.pop(key)
            self.assertEqual(before, after)

    def test_short_horizon_blocks_and_slots_clipped_not_rounded_or_clamped(self):
        cfg = self.modest_config(initial_state_mode="empty_start",
                                 horizon_close_min=16.0, horizon_drain_min=30.0,
                                 walkin_rates_per_min=(0.3, 0.3, 0.3),
                                 reservation_Slot_means=(8.0, 0.0, 0.0))
        parties, initial, staff = generate_replication_inputs(cfg, 9)
        walks = [p for p in parties if p.channel == Channel.WALK_IN]
        bookings = [p for p in parties if p.channel == Channel.RESERVATION]
        self.assertTrue(walks)
        self.assertTrue(all(0 <= p.checkin_time < 16.0 for p in walks))
        self.assertEqual({p.slot_time for p in bookings}, {0.0, 15.0})
        self.assertTrue(all(p.checkin_time != 16.0 for p in bookings))

    def test_zero_attendance_and_zero_scheduled_staff_are_valid(self):
        for cfg in (self.modest_config(scheduled_cleaners=0),
                    self.modest_config(scheduled_cleaners=3, cleaner_absent_prob=1.0)):
            with self.subTest(scheduled=cfg.scheduled_cleaners):
                self.assertEqual(generate_replication_inputs(cfg, 0)[2], 0)

    def test_first_slot_checkins_do_not_create_negative_time_s6_walkins(self):
        cfg = self.modest_config(reservation_Slot_means=(8.0, 1.5, 1.5),
                                 reservation_noshow_prob=0.0)
        ordinary = generate_replication_inputs(cfg, 0, master_seed=20261106)
        transformed = generate_replication_inputs(
            replace(cfg, channel_transform="WALKIN_ONLY"), 0, master_seed=20261106)
        first_slot = [p for p in ordinary[0] if p.slot_time == 0]
        self.assertTrue(first_slot)
        self.assertTrue(all(p.checkin_time >= 0 for p in first_slot))
        self.assertTrue(any(p.checkin_time == 0 for p in first_slot))
        before = {p.party_id: p.checkin_time for p in ordinary[0]}
        self.assertEqual(before, {p.party_id: p.checkin_time for p in transformed[0]})
        _, output = simulate(transformed[0], cfg=replace(cfg, channel_transform="WALKIN_ONLY"),
                             initial=transformed[1], cleaners=transformed[2])
        self.assertTrue(output.party_conservation_ok)

    def test_invalid_configuration_and_input_boundaries_rejected(self):
        for changes in (
            dict(horizon_close_min=0.0), dict(horizon_close_min=math.inf),
            dict(horizon_drain_min=100.0), dict(scheduled_cleaners=-1),
            dict(num_booths_4=-1), dict(walkin_size_probs=(0.5, -0.5)),
            dict(walkin_size_probs=(0.2, 0.2)), dict(clean_mean_booth4_min=0.0),
            dict(large_party_hold_mode="BAD"), dict(channel_transform="BAD"),
            dict(call_allowance_min=0.1), dict(return_validity_min=31.0),
            dict(dining_cap_min=61.0),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                generate_replication_inputs(self.modest_config(**changes), 0)
        with self.assertRaises(ValueError):
            simulate([], cleaners=-1)
        with self.assertRaises(ValueError):
            simulate([party(1), party(1)])
        for changes in (dict(raw_dining_duration=0.0), dict(base_cleaning_Scale=0.0),
                        dict(call1_resp_delay=-1.0), dict(withdrawal_time=-1.0),
                        dict(withdrawal_time=1.0, checkin_time=2.0)):
            with self.subTest(party=changes), self.assertRaises(ValueError):
                simulate([party(1, **changes)])
        with self.assertRaises(ValueError):
            simulate([], initial=[occupant(90, ("NO_SUCH_RESOURCE",), 5.0)])
        with self.assertRaises(ValueError):
            simulate([], initial=[occupant(90, ("B4_01",), 5.0),
                                  occupant(91, ("B4_01",), 6.0)])
        with self.assertRaises(ValueError):
            simulate([], initial=[occupant(90, ("B4_01",), 20.0,
                                           start=-1.0, raw_dining_duration=10.0)])

    def test_two_small_seeded_runs_have_independent_cohort_resource_accounting(self):
        for rep, policy in ((0, "BOOTH_VARIANT_A"), (1, "BOOTH_VARIANT_B")):
            cfg = self.modest_config(policy_id=policy, large_party_prob=0.1,
                                     large_party_hold_mode="OBSERVABLE_HOLD")
            parties, initial, cleaners = generate_replication_inputs(cfg, rep)
            pristine = complete_tape((parties, initial, cleaners))
            sim, out = simulate(parties, cfg=cfg, initial=initial, cleaners=cleaners)
            self.assertEqual(complete_tape((parties, initial, cleaners)), pristine)
            expected = 56.0 * 240.0
            self.assertTrue(math.isclose(sum(getattr(out, f) for f in AREA_FIELDS),
                                         expected, rel_tol=1e-10, abs_tol=1e-8))
            assert_accounting(self, sim, out)
            for at, resources, records in sim.dispatch_observations:
                for rid, u in resources.items():
                    if u.held_by_party_id is not None:
                        claimant = records[u.held_by_party_id]
                        self.assertIsNotNone(claimant.claimed_composite_id)
                        self.assertEqual(u.held_composite_id, claimant.claimed_composite_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
