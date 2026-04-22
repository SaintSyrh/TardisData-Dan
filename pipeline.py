"""
pipeline.py — Top-level pipeline orchestrator for TardisData.

Usage:
    python pipeline.py --step all
    python pipeline.py --step ingest
    python pipeline.py --step compute
    python pipeline.py --step signals
    python pipeline.py --step report
    python pipeline.py --step analyze   # runs all tf_*.py analysis scripts

Each step is idempotent: it checks whether its output already exists and skips
unless --force is passed.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import (
    DATA_CSV, CORRELATION_PKL, CASCADE_ENTRIES,
    CASCADE_SIGNALS_CSV, CASCADE_DETECTOR_PKL,
)


def run(script: Path, force: bool = False) -> None:
    print(f"\n{'='*60}")
    print(f"▶  {script.relative_to(ROOT)}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, str(script)], check=True)
    return result


STEPS = {
    "ingest": [
        (ROOT / "ingestion" / "download_minute_close.py", DATA_CSV),
    ],
    "compute": [
        (ROOT / "computation" / "correlate.py",              CORRELATION_PKL),
        (ROOT / "computation" / "cascade_entry_database.py", CASCADE_ENTRIES),
    ],
    "signals": [
        (ROOT / "computation" / "run_production_signals.py", CASCADE_SIGNALS_CSV),
    ],
    "report": [
        (ROOT / "reporting" / "build_reports.py",        None),
        (ROOT / "reporting" / "build_regime_reports.py", None),
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="TardisData pipeline orchestrator")
    parser.add_argument(
        "--step",
        choices=["all", "ingest", "compute", "signals", "report"],
        default="all",
        help="Pipeline step to run (default: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run step even if output already exists",
    )
    args = parser.parse_args()

    steps = list(STEPS.keys()) if args.step == "all" else [args.step]

    for step in steps:
        for script, output_file in STEPS[step]:
            if output_file and output_file.exists() and not args.force:
                print(f"[skip] {script.name} — output exists ({output_file.name})")
                continue
            run(script, args.force)

    print("\n✓ Pipeline complete.")


if __name__ == "__main__":
    main()
