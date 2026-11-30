# Sushiro-inspired restaurant seating simulation

This SEEM3410 project compares booth assignment rules in a synthetic dinner
rush. The report baseline includes abandonment by newly eligible solo diners
and pairs. Earliest-compatible seating serves as the analytical comparator.
See the [study guide](docs/COURSE_RELEASE.md) for assumptions, event ordering,
measurement definitions and the policy trade-offs.

## Reproduce the report

Run these commands with Python 3.13 from this repository. The full study uses
6,400 simulations. Add `--replications 2` to the runner for an 80-run check.

```text
python -m pip install -r requirements.txt
python -B -m unittest discover -s 06_Model/tests -p "test_*.py"
python -B -m unittest discover -s 09_Verification -p "test_*.py"
python -B 07_Experiments/run_abandonment_study.py --prior-s8 07_Experiments/results/course_expansion/replication_metrics.csv --output rerun/report
python -B 09_Verification/prepare_report_results.py --results rerun/report --prior-s8 07_Experiments/results/course_expansion --source-root .
```

To verify the [frozen report evidence](07_Experiments/results/report_abandonment),
pass that directory as `--results` and omit `--source-root`. Its manifest
records the original execution paths and source hashes. Use `--report-tex`
with a new path to generate the report's numerical tables.

The [offline seating visualizer](visualizer/index.html) replays a single
illustrative evening at a time. Its Japanese bookings replay uses the earlier
configuration with abandonment disabled.

## Reproduce the earlier experiments

The original run and the earlier Japanese booking comparison used no
abandonment. The course expansion introduced the patience setting that the
rebuilt report uses as its baseline. Use fresh output directories.

```text
python -B 07_Experiments/run_study.py --output-dir rerun/base
python -B 09_Verification/verify_statistics.py --results rerun/base/production --output rerun/base/statistics_receipt.json
python -B compare_expected.py --results rerun/base/production
python -B 07_Experiments/run_course_expansion.py --accepted 07_Experiments/results/accepted --output rerun/expansion
python -B 09_Verification/verify_course_expansion.py rerun/expansion
python -B 07_Experiments/run_kaggle_sushi_sensitivity.py --profile 07_Experiments/results/kaggle_sushi/booking_profile.json --output rerun/kaggle
```

Install `requirements-figures.txt` to rerender the original figures with
`07_Experiments/plot_results.py` or `07_Experiments/plot_course_expansion.py`.

## Attribution

SEEM3410 course materials informed the simulation methods. OpenAI Codex and
ChatGPT assisted with design, coding, testing and analysis. The study guide
identifies the public check-in and reservation-data sources.
