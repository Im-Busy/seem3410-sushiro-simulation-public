# Sushiro-inspired restaurant seating simulation

This SEEM3410 project compares four booth rules during a synthetic four-hour
dinner rush. Earliest-compatible seating is the reference policy. Queue-wide
priority is Rule A and Front-first priority is Rule B.

## Reproduce the report

Run from the repository root with Python 3.13. Use new output directories.
The report uses seed `20261106` and replication IDs `1000` through `1159`
across ten settings and four rules, for 6,400 runs. Add `--replications 2`
to the runner for an 80-run check.

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s 06_Model/tests -p "test_*.py"
python -B -m unittest discover -s 09_Verification -p "test_*.py"
python -B 07_Experiments/run_abandonment_study.py --output rerun/report
python -B 09_Verification/prepare_report_results.py --results rerun/report --source-root . --report-tex rerun/report-tables.tex
```

Use `rerun/report/paired_contrasts.csv` to check the presentation figures.
In the report baseline (`BASE_ABANDON_90`), `B - Reference` seats 6.16
more people in four hours and increases small-party walkaways by 2.51
percentage points. The 90-minute mean patience applies from eligibility to
newly eligible solo diners and pairs. Ticket expiry is a separate outcome.
The proposal used no patience clock. The report retains that comparison
as `SENS_NO_ABANDONMENT`, where Rule B seats 7.67 more people.

The [scenario configuration](06_Model/configs/scenarios.json) and
[course expansion settings](06_Model/course_expansion.json) record the
synthetic inputs. The booking sensitivity uses the included [aggregate
profile](07_Experiments/results/kaggle_sushi/booking_profile.json) from the
[Recruit reservation data](https://www.kaggle.com/datasets/anvesh525/recruit-restaurant-visitor-forecasting-data).
It represents scheduled bookings from 11 Japanese sushi restaurants. The
[Sushiro Hong Kong app instructions](https://www.facebook.com/SUSHIROHONGKONG/videos/613189672422879/)
provide context for check-in. The team had no observed branch records.

## Reproduce the proposal and earlier sensitivity runs

The original study and the earlier standalone booking sensitivity used no
patience clock. The course expansion introduced the patience setting used
as the final report baseline.

```sh
python -B 07_Experiments/run_study.py --output-dir rerun/base
python -B 09_Verification/verify_statistics.py --results rerun/base/production --output rerun/base/statistics_receipt.json
python -B compare_expected.py --results rerun/base/production
python -B 07_Experiments/run_course_expansion.py --accepted rerun/base --output rerun/expansion
python -B 09_Verification/verify_course_expansion.py rerun/expansion
python -B 07_Experiments/run_kaggle_sushi_sensitivity.py --profile 07_Experiments/results/kaggle_sushi/booking_profile.json --output rerun/kaggle
```

The report verifier accepts `--prior-s8 rerun/expansion` to compare its
baseline against the earlier patience study. The original plotting scripts
use `requirements-figures.txt`. Pass `--results rerun/base/production` or
`--results rerun/expansion` to the respective plotting script.

## Acknowledgements

We used OpenAI Codex and ChatGPT to assist with model design, Python
implementation and verification, simulation experiments, and drafting and
editing the project write-up. The authors are responsible for the analysis
and its accuracy.
