from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DOSEI_DATA_DIR", ROOT / "data" / "dose-i"))
WORK_DIR = Path(os.environ.get("DOSEI_WORK_DIR", ROOT / "work"))
FIG_DIR = Path(os.environ.get("DOSEI_FIG_DIR", ROOT / "figures"))

FEATURES_DIR = WORK_DIR / "features"
BENCH_DIR = WORK_DIR / "bench"
CACHE_DIR = BENCH_DIR / "cache"
RESULTS_DIR = BENCH_DIR / "results"
