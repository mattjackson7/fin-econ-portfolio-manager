"""Copy the Federal Reserve project's published results into data/fed_project/.

Run from the repo root:
    python3 data/load_fed_project.py
The files come from a fixed (pinned) version of the macro project, so this project's results
never change by surprise when that one does. To take a newer version, change COMMIT, rerun this
script and the report scripts, and tell the team.

Files copied:
    sho_params.json   the rule's parameters ("sho" = our rule, the critically damped "spring")
    comparison.csv    each quarter since 1960: actual fed funds rate, inflation, unemployment,
                      natural unemployment, neutral rate r*, and the rate our rule would set
"""
from pathlib import Path
from urllib.request import urlopen

REPO = "mattjackson7/macroeconomics-central-bank-project"
COMMIT = "344e71236d5253a78839c69dd635b96ca3cdcfd4"  # "Handoff documentation", Nov 30 2026
FILES = ["data/output/sho_params.json", "data/output/comparison.csv"]
OUT = Path(__file__).resolve().parent / "fed_project"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for f in FILES:
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{f}"
        with urlopen(url, timeout=60) as r:
            data = r.read()
        (OUT / Path(f).name).write_bytes(data)
        print(f"Saved {OUT / Path(f).name} ({len(data):,} bytes) from {REPO}@{COMMIT[:7]}")
    (OUT / "VERSION").write_text(f"{REPO}@{COMMIT}\n")


if __name__ == "__main__":
    main()
