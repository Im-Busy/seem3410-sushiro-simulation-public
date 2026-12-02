"""Deterministic regression tests for the seating discrete-event simulator.

Covers booth priority rules, rank keys, call timeouts, return windows,
dining caps, counter adjacency, large-party holds, conservation checks,
CRN alignment, and a hand-checkable trace.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from src.generators import generate_replication_inputs
from src.policies import (
    find_contiguous_counter_runs,
    select_booth_index_from_sizes,
)
from src.schema import (
    Channel,
    PartyRecord,
    PartyStatus,
    ResourceState,
    ResourceType,
    ResourceUnit,
    ScenarioConfig,
)
from src.simulator import SushiroSimulator, run_single_replication


def make_party(
    party_id: int,
    size: int,
    rank_time: float,
    checkin_time: float | None = 0.0,
    slot_time: float | None = None,
    channel: Channel = Channel.WALK_IN,
    raw_dine: float = 30.0,
    respond_call1: bool = True,
    call1_delay: float = 0.02,
    will_return: bool = False,
    return_delay: float = 10.0,
    respond_recall: bool = True,
    clean_scale: float = 1.0,
) -> PartyRecord:
    return PartyRecord(
        party_id=party_id,
        channel=channel,
        party_size=size,
        rank_time=rank_time,
        slot_time=slot_time,
        checkin_time=checkin_time,
        raw_dining_duration=raw_dine,
        will_respond_call1=respond_call1,
        call1_resp_delay=call1_delay,
        will_return_if_skipped=will_return,
        return_delay_after_skip=return_delay,
        will_respond_recall=respond_recall,
        recall_resp_delay=0.02,
        base_cleaning_Scale=clean_scale,
        incident_flag=0,
    )


class TestSushiroDES(unittest.TestCase):
    def test_01_five_user_booth_examples_and_diagnostics(self) -> None:
        user_examples = [
            ([3, 1, 1, 4], 1),
            ([1, 3, 4, 2], 2),
            ([1, 1, 1, 4], 4),
            ([2, 4, 3, 2], 2),
            ([3, 4, 3, 2], 1),
        ]
        for queue_sizes, expected_pos in user_examples:
            pos_a = select_booth_index_from_sizes(queue_sizes, booth_capacity=4, policy_id="BOOTH_VARIANT_A")
            pos_b = select_booth_index_from_sizes(queue_sizes, booth_capacity=4, policy_id="BOOTH_VARIANT_B")
            self.assertEqual(pos_a, expected_pos, f"Variant A mismatch on {queue_sizes}")
            self.assertEqual(pos_b, expected_pos, f"Variant B mismatch on {queue_sizes}")

        # Cases distinguishing queue-wide and front-first priority
        self.assertEqual(
            select_booth_index_from_sizes([1, 1, 1, 3, 4], booth_capacity=4, policy_id="BOOTH_VARIANT_A"),
            4,
        )
        self.assertEqual(
            select_booth_index_from_sizes([1, 1, 1, 3, 4], booth_capacity=4, policy_id="BOOTH_VARIANT_B"),
            5,
        )
        self.assertEqual(
            select_booth_index_from_sizes([1, 1, 1, 3], booth_capacity=4, policy_id="BOOTH_VARIANT_A"),
            4,
        )
        self.assertEqual(
            select_booth_index_from_sizes([1, 1, 1, 3], booth_capacity=4, policy_id="BOOTH_VARIANT_B"),
            1,
        )
        # Capacity enforcement: 4-seat booth cannot fit size 5 or 6
        self.assertEqual(
            select_booth_index_from_sizes([1, 5, 6, 2], booth_capacity=4, policy_id="BOOTH_VARIANT_A"),
            1,
        )
        self.assertEqual(
            select_booth_index_from_sizes([1, 5, 4, 2], booth_capacity=6, policy_id="BOOTH_VARIANT_B"),
            2,
        )

    def test_02_single_person_is_valid_party_entity(self) -> None:
        cfg = ScenarioConfig(
            scenario_id="TEST_SINGLE",
            policy_id="BOOTH_VARIANT_A",
            initial_state_mode="empty_start",
            num_booths_4=1,
            num_booths_6=0,
            counter_bars=(2,),
            horizon_close_min=60.0,
            horizon_drain_min=90.0,
        )
        p1 = make_party(party_id=1, size=1, rank_time=2.0, checkin_time=2.0, raw_dine=20.0)
        sim = SushiroSimulator(cfg, parties=[p1], initial_seated=[], effective_cleaners=1)
        out = sim.run()
        self.assertEqual(out.parties_seated_drain, 1)
        self.assertEqual(out.persons_served_drain, 1)
        self.assertTrue(out.party_conservation_ok)

    def test_03_immutable_rank_and_slot_checkin_separation(self) -> None:
        cfg = ScenarioConfig(
            scenario_id="TEST_RANK_SLOT",
            policy_id="FCFS_COMPAT",
            initial_state_mode="empty_start",
            num_booths_4=1,
            num_booths_6=0,
            counter_bars=(),
            horizon_close_min=120.0,
            horizon_drain_min=180.0,
            clean_mean_booth4_min=2.0,
        )
        # Occupant holds the single booth from t=0 until t=50 (cleaning finishes at t=52)
        occ = make_party(party_id=100, size=4, rank_time=-10.0, checkin_time=-10.0, raw_dine=50.0)
        # Reservation 1 booked 24h ago (rank=-1440) for slot t=60, checks in early at t=40
        res_late_slot = make_party(
            party_id=1,
            size=4,
            rank_time=-1440.0,
            slot_time=60.0,
            checkin_time=40.0,
            channel=Channel.RESERVATION,
            raw_dine=15.0,
        )
        # Walk-in arrives at t=45 (eligible at 45, rank=45)
        walkin = make_party(party_id=2, size=4, rank_time=45.0, checkin_time=45.0, raw_dine=15.0)
        # Reservation 2 booked 12h ago (rank=-720) for slot t=60, checks in at t=55
        res_due = make_party(
            party_id=3,
            size=4,
            rank_time=-720.0,
            slot_time=60.0,
            checkin_time=55.0,
            channel=Channel.RESERVATION,
            raw_dine=15.0,
        )
        # Another walk-in arrives at t=58
        walkin2 = make_party(party_id=4, size=4, rank_time=58.0, checkin_time=58.0, raw_dine=15.0)

        sim = SushiroSimulator(
            cfg,
            parties=[res_late_slot, walkin, res_due, walkin2],
            initial_seated=[(occ, ("B4_01",), 50.0)],
            effective_cleaners=1,
        )
        sim.run()
        # At t=52 when B4_01 finishes cleaning, res_late_slot (slot 60) is NOT eligible yet,
        # so walkin (party 2) MUST be seated first at ~52.02!
        self.assertAlmostEqual(sim.parties_by_id[2].seat_time or 0.0, 52.02, places=2)
        # Walkin departs 67.02, cleans until 69.02 -> now t=69.02 >= 60.0, both res_late_slot (-1440)
        # and res_due (-720) and walkin2 (58) are eligible; immutable rank seats res_late_slot first, then res_due, then walkin2!
        t_res1 = sim.parties_by_id[1].seat_time or 0.0
        t_res3 = sim.parties_by_id[3].seat_time or 0.0
        t_w4 = sim.parties_by_id[4].seat_time or 0.0
        self.assertLess(t_res1, t_res3)
        self.assertLess(t_res3, t_w4)
        self.assertEqual(sim.parties_by_id[1].rank_key, (-1440.0, 0, 1))

    def test_04_five_second_call_timeout_releases_table_immediately(self) -> None:
        cfg = ScenarioConfig(
            scenario_id="TEST_5S_RELEASE",
            policy_id="FCFS_COMPAT",
            initial_state_mode="empty_start",
            num_booths_4=1,
            num_booths_6=0,
            counter_bars=(),
            horizon_close_min=100.0,
            horizon_drain_min=130.0,
        )
        p_skip = make_party(
            party_id=1,
            size=3,
            rank_time=10.0,
            checkin_time=10.0,
            respond_call1=False,
            will_return=False,
        )
        p_next = make_party(
            party_id=2,
            size=3,
            rank_time=10.01,
            checkin_time=10.01,
            respond_call1=True,
            call1_delay=0.02,
        )
        sim = SushiroSimulator(cfg, parties=[p_skip, p_next], initial_seated=[], effective_cleaners=1)
        sim.run()
        # p_skip called at 10.0, times out at 10 + 5/60 = 10.083333, releasing B4_01 immediately
        self.assertAlmostEqual(sim.parties_by_id[1].first_call_time or 0.0, 10.0, places=5)
        self.assertAlmostEqual(sim.parties_by_id[1].skip_time or 0.0, 10.0 + 5.0 / 60.0, places=5)
        # p_next is called immediately at 10.083333 (NOT 30 minutes later!) and seated at 10.083333 + 0.02
        self.assertAlmostEqual(
            sim.parties_by_id[2].seat_time or 0.0,
            10.0 + 5.0 / 60.0 + 0.02,
            places=4,
        )
        self.assertEqual(sim.parties_by_id[1].status, PartyStatus.EXPIRED)
        self.assertAlmostEqual(sim.parties_by_id[1].expired_time or 0.0, 40.0, places=5)

    def test_05_first_call_thirty_minute_return_clock_and_unchanged_rank(self) -> None:
        cfg = ScenarioConfig(
            scenario_id="TEST_RETURN_RANK",
            policy_id="FCFS_COMPAT",
            initial_state_mode="empty_start",
            num_booths_4=1,
            num_booths_6=0,
            counter_bars=(),
            horizon_close_min=150.0,
            horizon_drain_min=200.0,
            clean_mean_booth4_min=2.0,
        )
        # Party 1 arrives at t=5, misses call (skips at 5.0833), returns 10 min later at t=15.0833 (< 35.0)
        p1 = make_party(
            party_id=1,
            size=4,
            rank_time=5.0,
            checkin_time=5.0,
            respond_call1=False,
            will_return=True,
            return_delay=10.0,
            respond_recall=True,
            raw_dine=15.0,
        )
        # Party 2 (older reservation, rank_time=-500, slot=12, checkin=12) becomes eligible at t=12!
        p_older_res = make_party(
            party_id=2,
            size=4,
            rank_time=-500.0,
            slot_time=12.0,
            checkin_time=12.0,
            channel=Channel.RESERVATION,
            raw_dine=15.0,
        )
        # Party 3 arrives at t=5.02 and takes the booth when p1 skips at 5.0833, dining for 15m -> departs ~20.1, clean ~22.1
        p3 = make_party(party_id=3, size=4, rank_time=5.02, checkin_time=5.02, raw_dine=15.0)
        # Party 4 arrives at t=14 (rank_time=14.0 > p1's rank_time=5.0)
        p4 = make_party(party_id=4, size=4, rank_time=14.0, checkin_time=14.0, raw_dine=15.0)

        sim = SushiroSimulator(cfg, parties=[p1, p_older_res, p3, p4], initial_seated=[], effective_cleaners=1)
        sim.run()
        # Deadline of p1 MUST be first_call_time (5.0) + 30.0 = 35.0 (NOT skip_time 5.0833 + 30)
        self.assertAlmostEqual(sim.parties_by_id[1].expiry_deadline or 0.0, 35.0, places=6)
        # When booth opens around t=22.1, active eligible queue has p_older_res (rank -500), p1 (rank 5.0), p4 (rank 14.0).
        # Unchanged-rank restoration means p1 DOES NOT jump ahead of p_older_res (-500), MUST wait behind p_older_res,
        # AND precedes p4 (14.0)!
        self.assertLess(sim.parties_by_id[2].seat_time or 0.0, sim.parties_by_id[1].seat_time or 0.0)
        self.assertLess(sim.parties_by_id[1].seat_time or 0.0, sim.parties_by_id[4].seat_time or 0.0)
        # Furthermore, p1 gets seated around t=39.14 (> 35.0!) because p1 returned at 15.0833 < 35.0;
        # stale expiry at t=35.0 MUST NOT cancel p1!
        self.assertGreater(sim.parties_by_id[1].seat_time or 0.0, 35.0)
        self.assertEqual(sim.parties_by_id[1].status, PartyStatus.COMPLETED)

    def test_06_stale_expiry_does_not_cancel_returned_or_seated_party(self) -> None:
        cfg = ScenarioConfig(
            scenario_id="TEST_STALE_EXPIRY",
            policy_id="FCFS_COMPAT",
            initial_state_mode="empty_start",
            num_booths_4=1,
            num_booths_6=0,
            counter_bars=(),
            horizon_close_min=120.0,
            horizon_drain_min=160.0,
            clean_mean_booth4_min=2.0,
        )
        p1 = make_party(
            party_id=1,
            size=3,
            rank_time=1.0,
            checkin_time=1.0,
            respond_call1=False,
            will_return=True,
            return_delay=5.0,
            raw_dine=45.0,
        )
        p2 = make_party(party_id=2, size=3, rank_time=1.02, checkin_time=1.02, raw_dine=10.0)
        sim = SushiroSimulator(cfg, parties=[p1, p2], initial_seated=[], effective_cleaners=1, record_trace=True)
        sim.run()
        # p1 called at 1.0 (expiry 31.0), skips at 1.0833, p2 seated 1.1033..11.1033, cleans till 13.1033.
        # p1 returned at 6.0833, gets seated at ~13.1233 and dines until 58.1233 (well past t=31.0 expiry!).
        self.assertEqual(sim.parties_by_id[1].status, PartyStatus.COMPLETED)
        noop_events = [e for e in sim.trace_events if e["event"] == "EXPIRY_DEADLINE_STALE_NOOP" and e["party_id"] == 1]
        self.assertEqual(len(noop_events), 1)

    def test_07_dining_duration_cap_60_and_separate_cleaning_queue(self) -> None:
        cfg = ScenarioConfig(
            scenario_id="TEST_CAP_CLEAN",
            policy_id="FCFS_COMPAT",
            initial_state_mode="empty_start",
            num_booths_4=2,
            num_booths_6=0,
            counter_bars=(),
            scheduled_cleaners=1,
            clean_mean_booth4_min=5.0,
            horizon_close_min=120.0,
            horizon_drain_min=160.0,
        )
        # p1 has raw dining 95.0 -> capped at 60.0! p2 has raw dining 25.0 -> departs early at 25.0!
        p1 = make_party(party_id=1, size=4, rank_time=0.0, checkin_time=0.0, call1_delay=0.0, raw_dine=95.0, clean_scale=1.0)
        p2 = make_party(party_id=2, size=4, rank_time=0.0, checkin_time=0.0, call1_delay=0.0, raw_dine=25.0, clean_scale=1.0)
        p3 = make_party(party_id=3, size=4, rank_time=60.0, checkin_time=60.0, call1_delay=0.0, raw_dine=60.0, clean_scale=1.0)
        sim = SushiroSimulator(cfg, parties=[p1, p2, p3], initial_seated=[], effective_cleaners=1)
        out = sim.run()
        self.assertAlmostEqual(sim.parties_by_id[1].depart_time or 0.0, 60.0, places=5)
        self.assertAlmostEqual(sim.parties_by_id[2].depart_time or 0.0, 25.0, places=5)
        self.assertGreater(out.cleaning_seat_min, 0.0)
        self.assertTrue(out.seat_minute_conservation_ok)

    def test_08_contiguous_counter_adjacency_and_whole_booth_exclusivity(self) -> None:
        # Build 2 counter bars of 3 seats each with non-contiguous free seats:
        # BAR_A: C_01 READY, C_02 OCCUPIED, C_03 READY; BAR_B: C_04 READY, C_05 OCCUPIED, C_06 READY (4 free total, max run=1!)
        units = [
            ResourceUnit("C_01", ResourceType.COUNTER, 1, "BAR_A", 1, state=ResourceState.READY),
            ResourceUnit("C_02", ResourceType.COUNTER, 1, "BAR_A", 2, state=ResourceState.OCCUPIED),
            ResourceUnit("C_03", ResourceType.COUNTER, 1, "BAR_A", 3, state=ResourceState.READY),
            ResourceUnit("C_04", ResourceType.COUNTER, 1, "BAR_B", 1, state=ResourceState.READY),
            ResourceUnit("C_05", ResourceType.COUNTER, 1, "BAR_B", 2, state=ResourceState.OCCUPIED),
            ResourceUnit("C_06", ResourceType.COUNTER, 1, "BAR_B", 3, state=ResourceState.READY),
        ]
        # Even though C_03 (BAR_A pos 3) and C_04 (BAR_B pos 1) are both READY, they are on different bars -> 0 runs of size 2!
        self.assertEqual(find_contiguous_counter_runs(units, required_seats=2), [])
        self.assertEqual(len(find_contiguous_counter_runs(units, required_seats=1)), 4)

        # Free C_02 -> BAR_A now has a contiguous run of 3
        units[1].state = ResourceState.READY
        self.assertEqual(find_contiguous_counter_runs(units, required_seats=3), [("C_01", "C_02", "C_03")])

    def test_09_large_party_observable_hold_and_release(self) -> None:
        cfg = ScenarioConfig(
            scenario_id="TEST_HOLD",
            policy_id="BOOTH_VARIANT_A",
            initial_state_mode="empty_start",
            large_party_hold_mode="OBSERVABLE_HOLD",
            num_booths_4=2,
            num_booths_6=2,
            counter_bars=(6, 6),
            horizon_close_min=150.0,
            horizon_drain_min=200.0,
            clean_mean_booth6_min=3.0,
        )
        # Occupy B6_01 for 15 min (B6_02 is READY at t=0!). A 11-person party arrives at t=2.0 needing (B6_01, B6_02).
        # B6_02 must enter HELD_READY and accrue held_idle_seat_min until B6_01 finishes dining (15.0) + cleaning (18.0)!
        occ_b6 = make_party(party_id=99, size=5, rank_time=-5.0, checkin_time=-5.0, raw_dine=15.0, clean_scale=1.0)
        p_large = make_party(party_id=1, size=11, rank_time=2.0, checkin_time=2.0, call1_delay=0.02, raw_dine=30.0)
        # Small walk-in of 4 arrives at t=3.0 -> must use free B4_01 while B6_02 is held for p_large
        p_med = make_party(party_id=2, size=4, rank_time=3.0, checkin_time=3.0, call1_delay=0.02, raw_dine=20.0)

        sim = SushiroSimulator(
            cfg,
            parties=[p_large, p_med],
            initial_seated=[(occ_b6, ("B6_01",), 15.0)],
            effective_cleaners=2,
        )
        out = sim.run()
        self.assertEqual(sim.parties_by_id[1].status, PartyStatus.COMPLETED)
        self.assertEqual(sim.parties_by_id[1].assigned_resources, ("B6_01", "B6_02"))
        self.assertGreater(out.held_idle_seat_min, 6.0 * 15.0)  # B6_02 held from t=2 to t=18 (~96 seat-min)
        self.assertAlmostEqual(sim.parties_by_id[2].seat_time or 0.0, 3.02, places=2)

    def test_10_conservation_of_parties_and_seat_minutes(self) -> None:
        for pol in ("BOOTH_VARIANT_A", "BOOTH_VARIANT_B"):
            cfg = ScenarioConfig(
                scenario_id="TEST_CONS", policy_id=pol, large_party_prob=0.05,
                large_party_hold_mode="OBSERVABLE_HOLD",
                walkin_rates_per_min=(0.03, 0.04, 0.02),
                reservation_Slot_means=(0.2, 0.4, 0.1),
            )
            out = run_single_replication(cfg, rep_id=0, master_seed=20261105)
            self.assertTrue(out.party_conservation_ok)
            self.assertTrue(out.seat_minute_conservation_ok)
            self.assertAlmostEqual(out.total_seat_minutes_window, 56 * 240.0, places=5)

    def test_11_crn_exogenous_input_alignment(self) -> None:
        cfg_fcfs = ScenarioConfig(scenario_id="CRN", policy_id="FCFS_COMPAT")
        cfg_a = ScenarioConfig(scenario_id="CRN", policy_id="BOOTH_VARIANT_A")
        cfg_b = ScenarioConfig(scenario_id="CRN", policy_id="BOOTH_VARIANT_B")

        p_fcfs, init_f, c_f = generate_replication_inputs(cfg_fcfs, rep_id=7, master_seed=20261105)
        p_a, init_a, c_a = generate_replication_inputs(cfg_a, rep_id=7, master_seed=20261105)
        p_b, init_b, c_b = generate_replication_inputs(cfg_b, rep_id=7, master_seed=20261105)

        self.assertEqual(c_f, c_a)
        self.assertEqual(c_a, c_b)
        self.assertEqual(len(p_fcfs), len(p_a))
        self.assertEqual(len(p_a), len(p_b))
        for x, y, z in zip(p_fcfs, p_a, p_b):
            self.assertEqual(x.party_id, y.party_id)
            self.assertEqual(y.party_id, z.party_id)
            self.assertEqual(x.rank_key, y.rank_key)
            self.assertEqual(y.rank_key, z.rank_key)
            self.assertEqual(x.party_size, y.party_size)
            self.assertAlmostEqual(x.raw_dining_duration, z.raw_dining_duration, places=12)

    def test_12_hand_checkable_deterministic_trace(self) -> None:
        cfg = ScenarioConfig(
            scenario_id="HAND_TRACE",
            policy_id="BOOTH_VARIANT_A",
            initial_state_mode="empty_start",
            num_booths_4=1,
            num_booths_6=0,
            counter_bars=(2,),
            horizon_close_min=50.0,
            horizon_drain_min=60.0,
            clean_mean_booth4_min=4.0,
            clean_mean_counter_min=2.0,
        )
        # Total seats = 4 + 2 = 6; window = 50 min -> total_seat_minutes = 300.0 exact.
        # P1 (size 4) arrives t=0.0, call delay 0.0, dines 20.0 -> occupies B4_01 on [0, 20] (80 person-min, 0 spare),
        # cleans on [20, 24] (16 cleaning seat-min).
        # P2 (size 1) arrives t=5.0, call delay 0.0, dines 10.0 -> occupies C_01 on [5, 15] (10 person-min),
        # cleans on [15, 17] (2 cleaning seat-min).
        # P3 (size 1) arrives t=10.0, call delay 0.0, dines 10.0 -> occupies C_02 on [10, 20] (10 person-min),
        # cleans on [20, 22] (2 cleaning seat-min; cleaner pool = 2 so both P1 and P3 clean in parallel at t=20!).
        p1 = make_party(1, size=4, rank_time=0.0, checkin_time=0.0, call1_delay=0.0, raw_dine=20.0, clean_scale=1.0)
        p2 = make_party(2, size=1, rank_time=5.0, checkin_time=5.0, call1_delay=0.0, raw_dine=10.0, clean_scale=1.0)
        p3 = make_party(3, size=1, rank_time=10.0, checkin_time=10.0, call1_delay=0.0, raw_dine=10.0, clean_scale=1.0)
        sim = SushiroSimulator(cfg, parties=[p1, p2, p3], initial_seated=[], effective_cleaners=2, record_trace=True)
        out = sim.run()

        self.assertAlmostEqual(out.total_seat_minutes_window, 300.0, places=6)
        self.assertAlmostEqual(out.occupied_person_seat_min, 80.0 + 10.0 + 10.0, places=6)
        self.assertAlmostEqual(out.occupied_spare_seat_min, 0.0, places=6)
        self.assertAlmostEqual(out.cleaning_seat_min, 16.0 + 2.0 + 2.0, places=6)
        self.assertAlmostEqual(out.dirty_waiting_seat_min, 0.0, places=6)
        self.assertAlmostEqual(out.ready_idle_seat_min, 300.0 - 100.0 - 20.0, places=6)
        self.assertAlmostEqual(out.mean_wait_checkin_min, 0.0, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

