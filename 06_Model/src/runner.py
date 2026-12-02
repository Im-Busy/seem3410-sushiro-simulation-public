"""CLI entry point for running the baseline seating simulation study."""

from pathlib import Path
import runpy
import sys


def main():
    model = Path(__file__).resolve().parents[1]
    candidates = (model.parent / "07_Experiments/run_study.py",
                  model / "run_study.py")
    script = next((path for path in candidates if path.is_file()), None)
    if script is None:
        raise FileNotFoundError("run_study.py must accompany the model package")
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
