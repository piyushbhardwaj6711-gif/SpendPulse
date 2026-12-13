"""Community Cloud entry point for the dashboard in SpendPulse-main."""
from pathlib import Path
import runpy
import sys

project = Path(__file__).resolve().parent / "SpendPulse-main"
if str(project) not in sys.path:
    sys.path.insert(0, str(project))
runpy.run_path(str(project / "app.py"), run_name="__main__")
