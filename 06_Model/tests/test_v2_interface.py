"""Verify required model schema fields, event priorities, and exports."""

import inspect
import unittest
from dataclasses import fields

from v2_support import config
import src
from src import policies, schema


class TestV2Interface(unittest.TestCase):
    def test_schema_additions_and_exact_priorities(self):
        self.assertIn("WITHDRAWN", schema.PartyStatus.__members__)
        for record, required in (
            (schema.PartyRecord, {"withdrawal_time", "withdraw_time", "return_count",
                                  "is_initial_waiter"}),
            (schema.ScenarioConfig, {"channel_transform"}),
            (schema.ReplicationOutput, {
                "interface_version", "withdrawn_parties_count", "skip_events_count",
                "return_events_count", "seated_in_service_at_close_count",
                "seated_in_service_at_drain_count", "restricted_elig_delay_min",
                "booth_occupied_capacity_seat_min", "booth_occupied_spare_seat_min",
                "counter_fragmentation_seat_min_2", "counter_fragmentation_seat_min_3",
                "booked_reservation_parties", "initial_state_counts",
                "status_counts_at_close", "status_counts_at_drain",
                "class_outcome_counts", "cohort_parties_seated_close",
                "cohort_persons_served_close", "initial_waiter_parties_seated_close",
                "initial_waiter_persons_served_close",
                "initial_waiter_parties_seated_drain", "initial_waiter_persons_served_drain",
                "window_class_counts", "initial_waiter_counts", "initial_waiter_wait_metrics",
            }),
        ):
            with self.subTest(record=record.__name__):
                self.assertTrue(required <= {field.name for field in fields(record)},
                                f"missing {required - {field.name for field in fields(record)}}")
        priorities = {
            "HORIZON_SNAPSHOT": 0, "PARTY_DEPARTURE": 10, "CLEANING_COMPLETE": 20,
            "CALL_ACCEPT_SEAT": 25, "CALL_TIMEOUT": 30, "PARTY_WITHDRAWAL": 35,
            "EXPIRY_DEADLINE": 40, "PARTY_RETURN_NOTIFY": 60, "SLOT_ELIGIBLE": 70,
            "PARTY_CHECKIN_ARRIVAL": 80, "RESERVATION_NOSHOW_CHECK": 85,
            "SIMULATION_END": 99,
        }
        for name, value in priorities.items():
            with self.subTest(priority=name):
                self.assertEqual(int(getattr(schema.EventPriority, name)), value)

    def test_keyword_only_complete_observable_context(self):
        for fn in (policies.predict_resource_ready_time_observable,
                   policies.select_best_composite_set_observable):
            with self.subTest(function=fn.__name__):
                parameter = inspect.signature(fn).parameters.get("observable_context")
                self.assertIsNotNone(parameter)
                self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
                self.assertIsNone(parameter.default)

    def test_public_package_exports_existing_schema_and_entry_points(self):
        names = (
            "Channel", "PartyRecord", "PartyStatus", "ResourceUnit", "ResourceType",
            "ResourceState", "CompositeSetSpec", "ScenarioConfig", "ReplicationOutput",
            "EventPriority", "SushiroSimulator", "build_layout_resources",
            "generate_replication_inputs", "select_party_for_booth",
            "select_booth_index_from_sizes", "find_contiguous_counter_runs",
            "predict_resource_ready_time_observable",
            "select_best_composite_set_observable", "run_single_replication",
        )
        for name in names:
            with self.subTest(export=name):
                self.assertTrue(hasattr(src, name), f"src.{name} missing")
        self.assertEqual(config().channel_transform, "NONE")


if __name__ == "__main__":
    unittest.main(verbosity=2)
