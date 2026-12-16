"""Paths shared by the analysis scripts."""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_NAME = os.environ.get("FEDAGAIN_RESULTS_DIR", "results_v2")
RESULTS = os.path.join(_ROOT, RESULTS_NAME)
# Figures are written next to the tables.
SRCPAPER_RESULTS = SRCPAPER_SUPP = os.path.join(RESULTS, "analysis", "final", "paper", "figures")
os.makedirs(SRCPAPER_RESULTS, exist_ok=True)
