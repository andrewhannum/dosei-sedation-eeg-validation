from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from paths import CACHE_DIR, DATA_DIR

FS_IN = 125
FS_OUT = 100
PEEG_COLS = 40


def cache_one(f: Path) -> str:
    rid = f.stem
    dst = CACHE_DIR / f"{rid}_eeg.npz"
    if dst.exists() and (CACHE_DIR / f"{rid}_peeg.parquet").exists():
        return f"{rid}: exists"
    try:
        d = pd.read_csv(f, usecols=["Time", "Intellivue/EEG_1", "Intellivue/EEG_2"])
        t_abs = pd.to_datetime(d.Time)
        origin = t_abs.iloc[0]
        ts = (t_abs - origin).dt.total_seconds().to_numpy()
        eeg = d[["Intellivue/EEG_1", "Intellivue/EEG_2"]]
        ok = eeg.notna().all(axis=1).to_numpy()
        te, xe = ts[ok], eeg.to_numpy()[ok].T
        grid = np.arange(te[0], te[-1], 1 / FS_IN)
        x = np.vstack([np.interp(grid, te, c) for c in xe])
        j = np.clip(np.searchsorted(te, grid), 1, len(te) - 1)
        near = np.minimum(np.abs(te[j] - grid), np.abs(grid - te[j - 1]))
        gap = near > 0.1
        sos = signal.butter(4, [0.5, 45], btype="band", fs=FS_IN, output="sos")
        x = signal.sosfiltfilt(sos, x, axis=1)
        x = signal.resample_poly(x, 4, 5, axis=1).astype(np.float32)
        t100 = grid[0] + np.arange(x.shape[1]) / FS_OUT
        bad = np.interp(t100, grid, gap.astype(float)) > 0
        art = pd.read_csv(
            DATA_DIR / "artifacts" / "artifacts" / "artifacts" / f"{rid}_artifacts.csv"
        )
        a0 = (pd.to_datetime(art.begin_idx) - origin.floor("s")).dt.total_seconds().to_numpy()
        a1 = (pd.to_datetime(art.end_idx) - origin.floor("s")).dt.total_seconds().to_numpy()
        for s, e in zip(
            a0[art.is_artifact.to_numpy()], a1[art.is_artifact.to_numpy()], strict=True
        ):
            bad[(t100 >= s) & (t100 < e)] = True
        np.savez(dst, x=x, t0=t100[0], bad=bad)
        pe = pd.read_csv(
            DATA_DIR / "pEEG" / "pEEG" / "pEEG" / f"{rid}_pEEG.csv", na_values=["?"]
        )
        out = pe.iloc[:, 1 : 1 + PEEG_COLS].astype(float)
        out["t"] = (pd.to_datetime(pe.iloc[:, 0]) - origin).dt.total_seconds().to_numpy()
        out.to_parquet(CACHE_DIR / f"{rid}_peeg.parquet")
        return f"{rid}: {x.shape[1] / FS_OUT / 60:.1f} min, bad {bad.mean():.3f}, pEEG {len(out)} s"
    except Exception as ex:
        return f"{rid}: FAILED {ex!r}"


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    files = sorted((DATA_DIR / "data" / "data").glob("*.csv"))
    with ProcessPoolExecutor(workers) as ex:
        for msg in ex.map(cache_one, files):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
