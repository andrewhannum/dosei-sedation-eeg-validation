from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pycatch22
from scipy import signal

from paths import DATA_DIR, FEATURES_DIR

FS_IN = 125
FS_OUT = 100


def lz_complexity(x: np.ndarray) -> float:
    s = (x > np.median(x)).astype(np.uint8).tobytes()
    i, c, n = 0, 0, len(s)
    seen = set()
    k = 1
    while i + k <= n:
        sub = s[i : i + k]
        if sub in seen and i + k < n:
            k += 1
            continue
        seen.add(sub)
        c += 1
        i += k
        k = 1
    return c * np.log2(n) / n


def epoch_features(e: np.ndarray) -> np.ndarray:
    f, P = signal.welch(e, fs=FS_OUT, nperseg=200, axis=-1)
    out = []
    for d in range(e.shape[0]):
        p = P[d]
        tot = p[(f >= 1) & (f < 15)].sum()
        rel = [
            p[(f >= 1) & (f < 4)].sum() / tot,
            p[(f >= 4) & (f < 8)].sum() / tot,
            p[(f >= 8) & (f < 12)].sum() / tot,
            p[(f >= 12) & (f < 15)].sum() / tot,
        ]
        pa = f[(f >= 8) & (f < 12)][np.argmax(p[(f >= 8) & (f < 12)])]
        ps = f[(f >= 12) & (f < 15)][np.argmax(p[(f >= 12) & (f < 15)])]
        m = (f >= 1) & (f < 25)
        cs = np.cumsum(p[m])
        edge = f[m][np.searchsorted(cs, 0.95 * cs[-1])]
        slope = np.polyfit(np.log(f[m]), np.log(p[m] + 1e-12), 1)[0]
        c22 = pycatch22.catch22_all(e[d].astype(float).tolist(), catch24=False)["values"]
        out.append([*rel, pa, ps, edge, slope, lz_complexity(e[d]), *c22])
    feat = np.nanmean(np.array(out, dtype=float), 0)
    coh = []
    for a, b in itertools.combinations(range(e.shape[0]), 2):
        fc, C = signal.coherence(e[a], e[b], fs=FS_OUT, nperseg=200)
        coh.append([C[(fc >= 1) & (fc < 4)].mean(), C[(fc >= 8) & (fc < 12)].mean()])
    return np.concatenate([feat, np.mean(coh, 0)])


def extract_one(f: Path) -> str:
    rid = f.stem
    dst = FEATURES_DIR / f"{rid}.parquet"
    if dst.exists() and (FEATURES_DIR / f"{rid}_events.parquet").exists():
        return f"{rid}: exists"
    try:
        d = pd.read_csv(
            f,
            usecols=[
                "Time",
                "Intellivue/EEG_1",
                "Intellivue/EEG_2",
                "SOC",
                "MOAAS",
                "Propofol",
                "Midazolam",
            ],
        )
        t = pd.to_datetime(d.Time)
        ts = (t - t.iloc[0]).dt.total_seconds().to_numpy()
        eeg = d[["Intellivue/EEG_1", "Intellivue/EEG_2"]].dropna()
        te = ts[eeg.index]
        grid = np.arange(te[0], te[-1], 1 / FS_IN)
        x = np.vstack([np.interp(grid, te, eeg[c].to_numpy()) for c in eeg.columns])
        sos = signal.butter(4, [0.5, 30], btype="band", fs=FS_IN, output="sos")
        x = signal.sosfiltfilt(sos, x, axis=1)
        x = signal.resample_poly(x, 4, 5, axis=1)
        g0 = grid[0]
        win, step = 6 * FS_OUT, 3 * FS_OUT
        starts = np.arange(0, x.shape[1] - win, step)
        F = np.array([epoch_features(x[:, s : s + win]) for s in starts])
        out = pd.DataFrame(F, columns=[f"f{i}" for i in range(F.shape[1])])
        out["t"] = g0 + (starts + win) / FS_OUT
        out["rid"] = rid
        out.to_parquet(dst)
        ev = pd.DataFrame(
            {
                "t": ts,
                "SOC": d.SOC,
                "MOAAS": d.MOAAS,
                "Propofol": d.Propofol,
                "Midazolam": d.Midazolam,
            }
        )
        ev = ev[ev[["SOC", "MOAAS", "Propofol", "Midazolam"]].notna().any(axis=1)]
        ev.to_parquet(FEATURES_DIR / f"{rid}_events.parquet")
        return f"{rid}: {len(out)} windows, {int(ev.SOC.notna().sum())} SOC marks"
    except Exception as ex:
        return f"{rid}: FAILED {ex!r}"


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    files = sorted((DATA_DIR / "data" / "data").glob("*.csv"))
    with ProcessPoolExecutor(workers) as ex:
        for msg in ex.map(extract_one, files):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
