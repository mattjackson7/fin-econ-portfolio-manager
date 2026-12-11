"""Bring every dataset up to date, in the right order, with one command.

Run from the repo root:
    python3 data/update_all.py                # data only (about a minute)
    python3 data/update_all.py --results      # also rerun the backtests, Fed link and shock watcher
    python3 data/update_all.py --robustness   # also the robustness tables (about an hour)

Steps (each one is an existing script, run as is):
    0. load_fund_info.py      public fund facts from Yahoo (fund size, expense ratio, inception)
    1. build_universe.py      the fund list from data/funds.csv (categories, ESG labels, duplicates)
    2. load_prices.py --refresh  every fund's full price history again from Yahoo (a full download
                              keeps dividend adjustments consistent; it also re-marks duplicates)
    3. load_macro.py          policy rate, 10-year yield, inflation, unemployment, natural unemployment
    4. load_factors.py        dollar, oil, bitcoin, credit spread (Scenarios page, currency hedging)
    5. load_fed_project.py    the Fed project's rule parameters and history (pinned version)
   with --results: report/run_backtests.py, report/fed_link.py, report/watch.py
   with --robustness: report/robustness.py

A GitHub Action (.github/workflows/update-data.yml) runs this every week and commits the result, so
everyone's data stay current; run it by hand before final numbers. Updated data change results
slightly (new days, and data providers revise the past), so regenerate results after updating.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_STEPS = [
    ["data/load_fund_info.py"],
    ["data/build_universe.py"],
    ["data/load_prices.py", "--refresh"],
    ["data/load_macro.py"],
    ["data/load_factors.py"],
    ["data/load_fed_project.py"],
]
RESULT_STEPS = [["report/run_backtests.py"], ["report/fed_link.py"], ["report/watch.py"]]
ROBUSTNESS_STEPS = [["report/robustness.py"]]


def run(step: list) -> bool:
    """Runs one script from the repo root; returns True if it succeeded. Output is shown as it goes."""
    print(f"\n=== {' '.join(step)}", flush=True)
    t = time.time()
    ok = subprocess.run([sys.executable, *step], cwd=ROOT).returncode == 0
    print(f"--- {'done' if ok else 'FAILED'} in {time.time() - t:.0f}s", flush=True)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", action="store_true", help="also rerun backtests, Fed link and the watcher")
    parser.add_argument("--robustness", action="store_true", help="also rerun the robustness tables (slow)")
    args = parser.parse_args()

    steps = DATA_STEPS + (RESULT_STEPS if args.results or args.robustness else []) + \
        (ROBUSTNESS_STEPS if args.robustness else [])
    failed = [" ".join(s) for s in steps if not run(s)]
    if failed:
        print(f"\nSome steps failed: {failed}. The other files were still updated; rerun the failed steps "
              "once the problem (usually a website being down) is fixed.")
        return 1
    print("\nEverything is up to date. Check the summaries above, run `python3 -m pytest`, then commit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
