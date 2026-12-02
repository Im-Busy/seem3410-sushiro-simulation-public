"""Compare generated numerical CSVs against expected SHA-256 checksums."""
import argparse
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=root / "results/accepted/production")
args = parser.parse_args()
expected = json.loads((root / "expected/numerical_sha256.json").read_text())
failures = []
for name, wanted in expected.items():
    path = args.results / name
    got = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if got != wanted:
        failures.append(name)
print(json.dumps({"status": "FAIL" if failures else "PASS",
                  "checked_csvs": len(expected), "failures": failures}, indent=2))
raise SystemExit(bool(failures))
