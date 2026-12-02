"""Tests for booth selection rules and composite-set readiness prediction."""

import copy
import itertools
import math
import unittest
from dataclasses import replace

from independent_oracles import BOOTH_CASES, POLICIES, booth_choice
from v2_support import config, party
from src.generators import build_layout_resources
from src.policies import (
    find_contiguous_counter_runs, predict_resource_ready_time_observable,
    select_best_composite_set_observable, select_booth_index_from_sizes,
    select_party_for_booth,
)
from src.schema import CompositeSetSpec, ResourceState, ResourceType, ResourceUnit


def snapshot(now=10.0, **jobs):
    result = dict(captured_at=now, cleaning_jobs=[], dirty_jobs=[],
                  occupied_jobs=[], offered_jobs=[])
    result.update(jobs)
    return result


def dirty(ids, at, pid, nominal):
    return dict(resource_ids=tuple(ids), dirty_time=at, party_id=pid,
                nominal_clean_min=nominal)


class TestV2BoothOracle(unittest.TestCase):
    def test_exact_matrix_both_index_conventions(self):
        for sizes, capacity, answers in BOOTH_CASES:
            q = [party(i + 1, size) for i, size in enumerate(sizes)]
            before = copy.deepcopy(q)
            for policy, one_based in zip(POLICIES, answers):
                with self.subTest(sizes=sizes, capacity=capacity, policy=policy):
                    expected = None if one_based is None else one_based - 1
                    self.assertEqual(select_party_for_booth(q, capacity, policy), expected)
                    self.assertEqual(select_booth_index_from_sizes(sizes, capacity, policy),
                                     one_based)
            self.assertEqual(q, before)

    def test_exhaustive_781_small_queues_two_capacities_three_policies(self):
        for length in range(5):
            for sizes in itertools.product((1, 2, 3, 4, 7), repeat=length):
                q = [party(i + 1, size) for i, size in enumerate(sizes)]
                for capacity, policy in itertools.product((4, 6), POLICIES):
                    with self.subTest(sizes=sizes, capacity=capacity, policy=policy):
                        expected = booth_choice(sizes, capacity, policy)
                        self.assertEqual(select_party_for_booth(q, capacity, policy), expected)

    def test_safeguard_thresholds_capacity_and_base_validation(self):
        q = [party(1, 1, eligible_time=0.0), party(2, 4, eligible_time=0.0)]
        q[0].bypass_count = 3
        self.assertEqual(select_party_for_booth(q, 4, "BOOTH_SAFEGUARD_FAIRNESS",
                                               now=24.0), 1)
        q[0].bypass_count = 4
        self.assertEqual(select_party_for_booth(q, 4, "BOOTH_SAFEGUARD_FAIRNESS"), 0)
        q[0].bypass_count = 0
        self.assertEqual(select_party_for_booth(q, 4, "BOOTH_SAFEGUARD_FAIRNESS",
                                               now=25.0), 0)
        for base in ("FCFS_COMPAT", "BOOTH_SAFEGUARD_FAIRNESS", "unknown"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                select_party_for_booth(q, 4, "BOOTH_SAFEGUARD_FAIRNESS",
                                       safeguard_base_variant=base)

    def test_counter_gaps_bar_boundaries_claims_and_canonical_runs(self):
        units = [
            ResourceUnit("C_04", ResourceType.COUNTER, 1, "BAR_B", 1),
            ResourceUnit("C_03", ResourceType.COUNTER, 1, "BAR_A", 3),
            ResourceUnit("C_01", ResourceType.COUNTER, 1, "BAR_A", 1),
        ]
        self.assertEqual(find_contiguous_counter_runs(units, 2), [])
        units.append(ResourceUnit("C_02", ResourceType.COUNTER, 1, "BAR_A", 2))
        self.assertEqual(find_contiguous_counter_runs(units, 2),
                         [("C_01", "C_02"), ("C_02", "C_03")])
        self.assertEqual(find_contiguous_counter_runs(list(reversed(units)), 3),
                         [("C_01", "C_02", "C_03")])
        units[-1].held_by_party_id = 99
        self.assertEqual(find_contiguous_counter_runs(units, 2), [])


class TestV2ObservablePrediction(unittest.TestCase):
    def setUp(self):
        self.cfg = config(num_booths_4=8, num_booths_6=2, counter_bars=(6, 6),
                          clean_mean_booth4_min=4.0, clean_mean_booth6_min=6.0,
                          dining_means_min=(30.0, 40.0, 50.0, 55.0))
        units, self.specs = build_layout_resources(self.cfg)
        self.units = {u.resource_id: u for u in units}

    def predict(self, rid, context=None, cleaners=1, rank=0, now=10.0):
        return predict_resource_ready_time_observable(
            self.units[rid], now, self.cfg, rank, cleaners,
            observable_context=context,
        )

    def choose(self, p=None, specs=None, context=None, cleaners=1):
        return select_best_composite_set_observable(
            party(90, 11) if p is None else p,
            self.specs if specs is None else specs, self.units,
            10.0, self.cfg, {}, cleaners, observable_context=context,
        )

    def test_no_snapshot_ready_zero_cleaner_and_busy_rejection(self):
        self.assertEqual(self.predict("B6_01"), 10.0)
        u = self.units["B6_01"]
        u.state = ResourceState.OCCUPIED
        u.last_seat_time = 0.0
        u.occupied_party_size = 6
        self.assertTrue(math.isinf(self.predict("B6_01", cleaners=0)))
        with self.assertRaises(ValueError):
            self.predict("B6_01")

    def test_one_busy_cleaner_unrelated_fifo_backlog_grouped_job(self):
        # One cleaner: busy to 12; unrelated B4 job 12..16; grouped
        # C_01/C_02 job 16..18. The two counter seats consume ONE job.
        self.units["B4_01"].state = ResourceState.CLEANING
        self.units["B4_01"].last_clean_start_time = 8.0
        for rid in ("B4_02", "C_01", "C_02"):
            self.units[rid].state = ResourceState.DIRTY_WAITING
        ctx = snapshot(
            cleaning_jobs=[dict(resource_ids=("B4_01",), clean_start=8.0,
                                nominal_clean_min=4.0)],
            dirty_jobs=[dirty(("B4_02",), 4.0, 1, 4.0),
                        dirty(("C_01", "C_02"), 5.0, 2, 2.0)],
        )
        before = copy.deepcopy((self.units, ctx))
        self.assertEqual(self.predict("B4_01", ctx), 12.0)
        self.assertEqual(self.predict("B4_02", ctx), 16.0)
        self.assertEqual(self.predict("C_01", ctx, rank=999), 18.0)
        self.assertEqual(self.predict("C_02", ctx, rank=0), 18.0)
        self.assertEqual((self.units, ctx), before)
        zero_ctx = copy.deepcopy(ctx)
        zero_ctx["cleaning_jobs"] = []
        zero_ctx["dirty_jobs"].insert(0, dirty(("B4_01",), 3.0, 3, 4.0))
        self.units["B4_01"].state = ResourceState.DIRTY_WAITING
        self.assertTrue(math.isinf(self.predict("C_01", zero_ctx, cleaners=0)))

    def test_two_busy_cleaners_occupied_and_offered_release_jobs(self):
        for rid, state in (
            ("B4_01", ResourceState.CLEANING),
            ("B4_02", ResourceState.CLEANING),
            ("B4_03", ResourceState.DIRTY_WAITING),
            ("C_01", ResourceState.DIRTY_WAITING),
            ("C_02", ResourceState.DIRTY_WAITING),
            ("B6_01", ResourceState.OCCUPIED),
            ("B4_04", ResourceState.OFFERED),
        ):
            self.units[rid].state = state
        self.units["B6_01"].last_seat_time = -20.0
        self.units["B6_01"].occupied_party_size = 6
        ctx = snapshot(
            cleaning_jobs=[
                dict(resource_ids=("B4_01",), clean_start=8.0, nominal_clean_min=4.0),
                dict(resource_ids=("B4_02",), clean_start=9.0, nominal_clean_min=4.0),
            ],
            dirty_jobs=[dirty(("C_01", "C_02"), 4.0, 1, 2.0),
                        dirty(("B4_03",), 5.0, 2, 4.0)],
            occupied_jobs=[dict(resource_ids=("B6_01",), party_id=3,
                                party_size=6, seat_time=-20.0, nominal_clean_min=6.0)],
            offered_jobs=[dict(resource_ids=("B4_04",), party_id=4,
                               party_size=4, offer_deadline=10.05, nominal_clean_min=4.0)],
        )
        # Availability 12,13; grouped counter 12..14, B4 13..17;
        # occupied release at -20+50=30, clean to36;
        # offered predicted release 10.05+40=50.05, clean to54.05.
        for rid, expected in (("C_01", 14.0), ("C_02", 14.0),
                              ("B4_03", 17.0), ("B6_01", 36.0), ("B4_04", 54.05)):
            with self.subTest(rid=rid):
                self.assertEqual(self.predict(rid, ctx, cleaners=2), expected)
        ctx["occupied_jobs"][0]["seat_time"] = -49.0
        self.units["B6_01"].last_seat_time = -49.0
        # age59, cap leaves1 rather than the estimator's two-minute floor.
        self.assertEqual(self.predict("B6_01", ctx, cleaners=2), 20.0)

    def test_long_unrelated_future_release_delays_the_candidate(self):
        # Existing dirty job consumes the cleaner until 30, so the occupied
        # candidate's estimated departure at 20 cannot clean until 30..36.
        self.units["B4_01"].state = ResourceState.DIRTY_WAITING
        self.units["B6_01"].state = ResourceState.OCCUPIED
        self.units["B6_01"].last_seat_time = -30.0
        self.units["B6_01"].occupied_party_size = 6
        ctx = snapshot(
            dirty_jobs=[dirty(("B4_01",), 5.0, 1, 20.0)],
            occupied_jobs=[dict(resource_ids=("B6_01",), party_id=2, party_size=6,
                                seat_time=-30.0, nominal_clean_min=6.0)],
        )
        self.assertEqual(self.predict("B6_01", ctx), 36.0)
        expected = self.choose(context=ctx)
        self.assertEqual(expected[0].composite_id, "COMP_10_12_B6B6")
        self.assertEqual(expected[1], 36.0)

    def test_snapshot_errors_are_rejected(self):
        self.units["B6_01"].state = ResourceState.DIRTY_WAITING
        valid = snapshot(dirty_jobs=[dirty(("B6_01",), 5.0, 1, 6.0)])
        bad_cases = []
        stale = copy.deepcopy(valid)
        stale["captured_at"] = 9.0
        bad_cases.append(stale)
        missing = copy.deepcopy(valid)
        missing["dirty_jobs"] = []
        bad_cases.append(missing)
        duplicate = copy.deepcopy(valid)
        duplicate["dirty_jobs"] *= 2
        bad_cases.append(duplicate)
        negative = copy.deepcopy(valid)
        negative["dirty_jobs"][0]["nominal_clean_min"] = -1.0
        bad_cases.append(negative)
        nonfinite = copy.deepcopy(valid)
        nonfinite["dirty_jobs"][0]["nominal_clean_min"] = float("nan")
        bad_cases.append(nonfinite)
        incomplete = copy.deepcopy(valid)
        del incomplete["offered_jobs"]
        bad_cases.append(incomplete)
        for i, ctx in enumerate(bad_cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                self.predict("B6_01", ctx)

    def test_ready_complete_sets_none_mode_ties_and_foreign_claims(self):
        p = party(90, 7)
        for specs in (self.specs, list(reversed(self.specs))):
            result = self.choose(p, specs)
            self.assertEqual((result[0].composite_id, result[1]), ("COMP_7_9_A", 10.0))
        self.units["B6_01"].state = ResourceState.OFFERED
        result = self.choose(p)
        self.assertEqual(result[0].composite_id, "COMP_7_9_B")
        self.units["B6_02"].held_by_party_id = 999
        self.assertIsNone(self.choose(p))

    def test_invalid_members_capacity_graph_and_size_are_not_admitted(self):
        invalid = [
            CompositeSetSpec("BAD_MISSING", 10, 12, ("B6_01", "MISSING"), 12),
            CompositeSetSpec("BAD_DUP", 10, 12, ("B6_01", "B6_01"), 12),
            CompositeSetSpec("BAD_SUM", 10, 12, ("B6_01", "B6_02"), 99),
            CompositeSetSpec("BAD_EDGE", 7, 9, ("B6_01", "C_07", "C_08", "C_09"), 9),
            CompositeSetSpec("BAD_8_FOR_10", 10, 12, ("B4_01", "B4_02"), 8),
        ]
        for spec in invalid:
            with self.subTest(spec=spec.composite_id):
                self.assertIsNone(self.choose(party(90, spec.min_party_size), [spec]))
        self.assertIsNone(self.choose(party(90, 13)))

    def test_latent_party_attributes_cannot_change_observable_predictions(self):
        self.units["B6_01"].state = ResourceState.OCCUPIED
        self.units["B6_01"].last_seat_time = 0.0
        self.units["B6_01"].occupied_party_size = 6
        ctx = snapshot(occupied_jobs=[dict(resource_ids=("B6_01",), party_id=1,
                                          party_size=6, seat_time=0.0,
                                          nominal_clean_min=6.0)])
        p = party(90, 11)
        before = copy.deepcopy((self.units, self.specs, ctx, p))
        first = self.choose(p, context=ctx)
        altered = replace(p, raw_dining_duration=1000.0, base_cleaning_Scale=0.001,
                          incident_flag=1, call1_resp_delay=1000.0,
                          will_respond_call1=False, withdrawal_time=30.0)
        second = self.choose(altered, context=copy.deepcopy(ctx))
        self.assertEqual(first, second)
        self.assertEqual(first[1], 56.0)
        self.assertEqual((self.units, self.specs, ctx, p), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
