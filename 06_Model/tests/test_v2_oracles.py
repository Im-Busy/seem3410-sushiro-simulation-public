"""Self-checks for reference test fixtures and test module syntax."""

import ast
import unittest
from fractions import Fraction
from pathlib import Path

from independent_oracles import (
    BOOTH_CASES, POLICIES, TRACE_AREAS, TRACE_INTERVALS, booth_choice,
)


class TestIndependentOracles(unittest.TestCase):
    def test_booth_matrix_agrees_with_declarative_oracle(self):
        for sizes, capacity, answers in BOOTH_CASES:
            for policy, answer in zip(POLICIES, answers):
                with self.subTest(sizes=sizes, capacity=capacity, policy=policy):
                    zero = booth_choice(sizes, capacity, policy)
                    self.assertEqual(None if zero is None else zero + 1, answer)

    def test_hand_trace_interval_areas(self):
        names = (
            "occupied_person_seat_min", "occupied_spare_seat_min",
            "offered_seat_min", "cleaning_seat_min", "ready_idle_seat_min",
            "counter_fragmentation_seat_min_2", "counter_fragmentation_seat_min_3",
        )
        last = Fraction(0)
        totals = dict.fromkeys(names, Fraction(0))
        for left, right, *rates in TRACE_INTERVALS:
            self.assertEqual(left, last)
            self.assertEqual(sum(rates[:5]), 6)
            self.assertGreater(right, left)
            for name, rate in zip(names, rates):
                totals[name] += (right - left) * rate
            last = right
        self.assertEqual(last, 50)
        for name, total in totals.items():
            self.assertEqual(total, TRACE_AREAS[name], name)
        self.assertEqual(sum(TRACE_AREAS[n] for n in names[:5]), 300)

    def test_all_test_python_files_parse_without_bytecode_writes(self):
        for path in Path(__file__).parent.glob("*.py"):
            with self.subTest(file=path.name):
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
