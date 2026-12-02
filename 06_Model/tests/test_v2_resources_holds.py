"""Tests for cleaning turnover and large-party composite seat holds."""

import unittest

from v2_support import config, occupant, party
from v2_simulation_support import RecordingSimulator, simulate
from src.schema import PartyStatus, ResourceState

ALLOWANCE = 5.0 / 60.0


class TestV2Resources(unittest.TestCase):
    def test_early_departure_cap_and_no_size_multiplier(self):
        for size, raw, duration in ((1, 7.0, 7.0), (4, 7.0, 7.0),
                                    (6, 95.0, 60.0), (12, 95.0, 60.0)):
            with self.subTest(size=size, raw=raw):
                cfg = config(num_booths_4=1, num_booths_6=2, counter_bars=(6, 6))
                sim, out = simulate([party(1, size, raw_dining_duration=raw)], cfg=cfg)
                p = sim.parties_by_id[1]
                self.assertEqual(p.depart_time - p.seat_time, duration)
                completions = [(at, data) for at, name, data in sim.scheduled
                               if name == "CLEANING_COMPLETE" and data.get("party_id") == 1]
                self.assertEqual(len(completions), 1)
                self.assertEqual(tuple(completions[0][1]["resource_ids"]),
                                 p.assigned_resources)
                self.assertGreater(completions[0][0], p.depart_time)

    def test_counter_and_composite_depart_and_clean_as_one_task(self):
        for size, expected_resources, clean_duration in (
            (3, ("C_01", "C_02", "C_03"), 2.0),
            (9, ("B6_01", "C_01", "C_02", "C_03"), 3.0),
            (12, ("B6_01", "B6_02"), 3.0),
        ):
            with self.subTest(size=size):
                sim, out = simulate([party(1, size, raw_dining_duration=5.0)],
                                    cfg=config(num_booths_6=2, counter_bars=(6, 6)))
                p = sim.parties_by_id[1]
                self.assertEqual(p.assigned_resources, expected_resources)
                completions = [(at, data) for at, name, data in sim.scheduled
                               if name == "CLEANING_COMPLETE" and data.get("party_id") == 1]
                self.assertEqual(len(completions), 1)
                self.assertEqual(completions[0][0], 5.0 + clean_duration)
                self.assertEqual(tuple(completions[0][1]["resource_ids"]),
                                 expected_resources)

    def test_positive_clean_scale_below_old_floor_and_revealed_incident(self):
        sim, out = simulate([party(1, raw_dining_duration=1.0,
                                  base_cleaning_Scale=0.01, incident_flag=1)],
                            cfg=config(incident_multiplier=3.0))
        complete_at = [at for at, name, data in sim.scheduled
                       if name == "CLEANING_COMPLETE" and data.get("party_id") == 1]
        self.assertEqual(len(complete_at), 1)
        self.assertAlmostEqual(complete_at[0], 1.06)

    def test_one_cleaner_fifo_dirty_area_and_whole_booth_exclusivity(self):
        # Both initial parties depart10. Resource-ID FIFO cleans B4_01 10..12,
        # then B4_02 12..14; its four dirty seats wait2 =>8 seat-minutes.
        initial = [occupant(91, ("B4_02",), 10.0, size=1),
                   occupant(90, ("B4_01",), 10.0, size=1)]
        sim, out = simulate([party(1, 1, at=1.0), party(2, 1, at=1.0)],
                            cfg=config(num_booths_4=2, horizon_close_min=20.0,
                                       horizon_drain_min=40.0),
                            initial=initial)
        self.assertEqual(sim.parties_by_id[1].seat_time, 12.0)
        self.assertEqual(sim.parties_by_id[2].seat_time, 14.0)
        self.assertEqual(out.dirty_waiting_seat_min, 8.0)
        self.assertEqual(out.cleaning_seat_min, 16.0)

    def test_zero_cleaner_preserved_dirty_jobs_never_complete(self):
        sim, out = simulate([party(1, raw_dining_duration=1.0), party(2, at=2.0)],
                            cleaners=0, cfg=config(scheduled_cleaners=0))
        self.assertEqual(out.effective_cleaners, 0)
        self.assertIsNone(sim.parties_by_id[2].first_call_time)
        self.assertEqual(sim.resources_by_id["B4_01"].state, ResourceState.DIRTY_WAITING)
        self.assertEqual(out.cleaning_seat_min, 0.0)
        self.assertEqual(out.dirty_waiting_seat_min, 4.0 * 239.0)
        self.assertEqual([name for at, name, data in sim.scheduled
                          if name == "CLEANING_COMPLETE"], [])

    def test_sizes_seven_through_twelve_use_ready_sets_even_hold_mode_none(self):
        for mode in ("NONE", "OBSERVABLE_HOLD"):
            for size in range(7, 13):
                with self.subTest(mode=mode, size=size):
                    sim, out = simulate([party(1, size)], cfg=config(
                        num_booths_4=1, num_booths_6=2, counter_bars=(6, 6),
                        large_party_hold_mode=mode))
                    p = sim.parties_by_id[1]
                    self.assertEqual(p.seat_time, 0.0)
                    expected = ("B6_01", "C_01", "C_02", "C_03") if size <= 9 else (
                        "B6_01", "B6_02")
                    self.assertEqual(p.assigned_resources, expected)
                    self.assertGreaterEqual(p.assigned_capacity, size)

    def test_two_four_seat_booths_do_not_seat_ten_or_split(self):
        sim, out = simulate([party(1, 10)], cfg=config(num_booths_4=2))
        self.assertIsNone(sim.parties_by_id[1].first_call_time)
        self.assertEqual(out.unfinished_at_drain_count, 1)
        self.assertEqual(out.ready_idle_seat_min, 8.0 * 240.0)


class TestV2Holds(unittest.TestCase):
    def held_config(self, **overrides):
        values = dict(num_booths_4=1, num_booths_6=2, counter_bars=(),
                      large_party_hold_mode="OBSERVABLE_HOLD")
        values.update(overrides)
        return config(**values)

    def test_early_ready_member_held_occupied_sibling_continues_unrelated_seating(self):
        sim, out = simulate([
            party(1, 11, at=2.0), party(2, 4, at=3.0),
        ], cfg=self.held_config(),
            initial=[occupant(90, ("B6_01",), 15.0, size=5)], cleaners=2)
        self.assertEqual(sim.parties_by_id[1].seat_time, 18.0)
        self.assertEqual(sim.parties_by_id[90].depart_time, 15.0)
        self.assertEqual(sim.parties_by_id[2].assigned_resources, ("B4_01",))
        self.assertEqual(sim.parties_by_id[2].seat_time, 3.0)
        self.assertEqual(out.held_idle_seat_min, 6.0 * (18.0 - 2.0))
        at_three = [r for at, r, p in sim.dispatch_observations if at == 3.0]
        self.assertTrue(at_three)
        self.assertEqual(at_three[0]["B6_01"].state, ResourceState.OCCUPIED)
        self.assertEqual(at_three[0]["B6_02"].state, ResourceState.HELD_READY)

    def test_miss_releases_entire_offer_for_normal_seating(self):
        sim, out = simulate([
            party(1, 11, at=2.0, will_respond_call1=False),
            party(2, 6, at=17.0),
        ], cfg=self.held_config(num_booths_4=0),
            initial=[occupant(90, ("B6_01",), 15.0, size=5)], cleaners=2)
        p = sim.parties_by_id[1]
        self.assertAlmostEqual(p.skip_time, 18.0 + ALLOWANCE)
        self.assertAlmostEqual(sim.parties_by_id[2].seat_time, 18.0 + ALLOWANCE)
        self.assertEqual(p.claimed_composite_id, None)
        self.assertEqual(p.expiry_deadline, 48.0)
        self.assertTrue(all(u.held_by_party_id is None
                            for u in sim.resources_by_id.values()))

    def test_withdrawal_releases_hold_without_interrupting_occupied_sibling(self):
        sim, out = simulate([
            party(1, 11, at=2.0, withdrawal_time=10.0),
            party(2, 6, at=11.0),
        ], cfg=self.held_config(num_booths_4=0),
            initial=[occupant(90, ("B6_01",), 15.0, size=5)], cleaners=2)
        p = sim.parties_by_id[1]
        self.assertEqual(p.status, PartyStatus.WITHDRAWN)
        self.assertEqual(p.withdraw_time, 10.0)
        self.assertIsNone(p.first_call_time)
        self.assertEqual(sim.parties_by_id[2].seat_time, 11.0)
        self.assertEqual(sim.parties_by_id[2].assigned_resources, ("B6_02",))
        self.assertEqual(sim.parties_by_id[90].depart_time, 15.0)
        self.assertEqual(out.held_idle_seat_min, 48.0)

    def test_withdrawal_invalidates_pending_acceptance_and_timeout(self):
        sim, out = simulate([
            party(1, 11, withdrawal_time=0.02, call1_resp_delay=0.05),
            party(2, 6, at=0.03),
        ], cfg=self.held_config(num_booths_4=0))
        p = sim.parties_by_id[1]
        self.assertEqual(p.status, PartyStatus.WITHDRAWN)
        self.assertIsNone(p.seat_time)
        self.assertEqual(p.skip_count, 0)
        self.assertEqual(sim.parties_by_id[2].seat_time, 0.03)
        self.assertEqual(out.withdrawn_parties_count, 1)

    def test_two_large_parties_never_overlap_claims_and_end_releases_without_dispatch(self):
        cfg = self.held_config(num_booths_4=0, horizon_close_min=2.0,
                               horizon_drain_min=5.0)
        sim, out = simulate([party(1, 11), party(2, 11, at=1.0)], cfg=cfg,
                            initial=[occupant(90, ("B6_01",), 10.0, size=5)])
        claimed = [p for at, r, ps in sim.dispatch_observations for p in ps.values()
                   if p.party_id == 2 and p.claimed_composite_id is not None]
        self.assertEqual(claimed, [])
        self.assertEqual(out.unfinished_at_drain_count, 2)
        self.assertIsNone(sim.parties_by_id[1].first_call_time)
        self.assertEqual(sim.resources_by_id["B6_01"].state, ResourceState.OCCUPIED)
        self.assertEqual(sim.resources_by_id["B6_02"].state, ResourceState.READY)
        self.assertTrue(all(u.held_by_party_id is None
                            for u in sim.resources_by_id.values()))
        self.assertTrue(all(p.claimed_composite_id is None
                            for p in sim.parties_by_id.values()))

    def test_infeasible_old_claim_releases_own_ready_member_preserves_other_work(self):
        # Verify an invalidated claim releases its ready booth without affecting other work.
        sim = RecordingSimulator(self.held_config(num_booths_4=0),
                                 [party(1, 11)], [], 1)
        p = sim.parties_by_id[1]
        p.status = PartyStatus.ACTIVE_ELIGIBLE
        p.eligible_time = 0.0
        p.claimed_composite_id = "COMP_10_12_B6B6"
        a, b = (sim.resources_by_id[rid] for rid in ("B6_01", "B6_02"))
        a.state = ResourceState.HELD_READY
        a.held_by_party_id = 1
        a.held_composite_id = p.claimed_composite_id
        b.state = ResourceState.CLEANING
        b.held_by_party_id = 999
        b.held_composite_id = "ANOTHER_CLAIM"
        sim.dispatch_seating()
        self.assertIsNone(p.claimed_composite_id)
        self.assertIsNone(a.held_by_party_id)
        self.assertEqual(a.state, ResourceState.READY)
        self.assertEqual(b.state, ResourceState.CLEANING)
        self.assertEqual(b.held_by_party_id, 999)

    def test_zero_cleaners_cannot_establish_incomplete_hold(self):
        sim, out = simulate([party(1, 11, at=1.0), party(2, 6, at=2.0)],
                            cfg=self.held_config(num_booths_4=0), cleaners=0,
                            initial=[occupant(90, ("B6_01",), 10.0, size=5)])
        self.assertIsNone(sim.parties_by_id[1].claimed_composite_id)
        self.assertEqual(sim.parties_by_id[2].seat_time, 2.0)
        self.assertEqual(out.held_idle_seat_min, 0.0)

    def test_latent_future_departure_cleaning_incident_does_not_change_present_claim(self):
        claims = []
        for residual, scale, incident in ((15.0, 1.0, 0), (25.0, 4.0, 1)):
            # Identical observed start times and party sizes must tie-break to A regardless of hidden durations.
            initial = [occupant(90, ("B6_01",), residual, size=5, start=-10.0,
                                base_cleaning_Scale=scale, incident_flag=incident),
                       occupant(91, ("B6_02",), 40.0 - residual, size=5, start=-10.0,
                                base_cleaning_Scale=5.0 - scale, incident_flag=1 - incident)]
            sim, out = simulate([party(1, 9, at=2.0)], cfg=self.held_config(
                num_booths_4=0, counter_bars=(6, 6)), initial=initial, cleaners=2)
            observations = [ps[1].claimed_composite_id for at, rs, ps
                            in sim.dispatch_observations if at == 2.0]
            self.assertTrue(observations)
            claims.append(observations[0])
        self.assertEqual(claims, ["COMP_7_9_A", "COMP_7_9_A"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
