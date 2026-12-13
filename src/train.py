"""Forward root-level training to the same source as the Cloud app."""

from pathlib import Path
import runpy
import sys

source = Path(__file__).resolve().parents[1] / "SpendPulse-main" / "spendpulse"
sys.path.insert(0, str(source))
runpy.run_path(str(source / "train.py"), run_name="__main__")
