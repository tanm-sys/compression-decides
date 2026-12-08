"""Rebuild all eight publication figures in dependency-safe order."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
SCRIPTS = [
    "make_fig_pipeline.py",
    "make_fig_mechanism.py",
    "make_fig_coverage.py",
    "make_fig_frontier.py",
    "make_fig_examples.py",
    "make_fig_jpegsurvival.py",
    "make_fig_surrogate.py",
    "make_fig_basis.py",
]


def main():
    for script in SCRIPTS:
        subprocess.run([sys.executable, str(SRC / script)], check=True)


if __name__ == "__main__":
    main()
