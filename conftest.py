import sys
from pathlib import Path

# Ensure the project root (where clean_app.py / eeg_signal.py live) is
# importable from tests/, regardless of pytest's import-mode heuristics.
sys.path.insert(0, str(Path(__file__).resolve().parent))
