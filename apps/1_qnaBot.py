"""Legacy entry point preserved for compatibility; delegates to streamlit_app.py."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

runpy.run_path(str(ROOT_DIR / "streamlit_app.py"), run_name="__main__")
