from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import run_benchmark as B
from paths import FEATURES_DIR


def main() -> None:
    st = B.static()
    feats, sens = {}, []
    for f in sorted(FEATURES_DIR.glob("10-*.parquet")):
        if f.stem.endswith("_events"):
            continue
        rid = f.stem
        w = pd.read_parquet(f)
        ev = pd.read_parquet(FEATURES_DIR / f"{rid}_events.parquet")
        bol, soc = ev[ev.Propofol.notna()], ev[ev.SOC.notna()].sort_values("t")
        sid = int(rid.split("-")[1])
        if bol.empty or sid not in st.index:
            continue
        p = st.loc[sid]
        fc = [c for c in w.columns if c.startswith("f")]
        pre = w[w.t < bol.t.min()]
        if len(pre) >= 20:
            feats[rid] = pre[fc].median()
        loc = soc[soc.SOC == 0]
        if len(loc) and len(pre) >= 20:
            r = B.pk_rates("schnider", float(p.age), float(p.weight), float(p.height), p.sex == "male")
            t_loc = int(loc.t.iloc[0])
            ce_trace = B.simulate_ce(t_loc + 2, bol.t.to_numpy(), bol.Propofol.to_numpy(), r)
            sens.append(
                {
                    "rid": rid,
                    "ce_loc": float(ce_trace[t_loc]),
                    "age": p.age,
                    "male": float(p.sex == "male"),
                    "bmi": p.bmi,
                    "asa": p.ASA,
                    "dose_loc": bol[bol.t <= loc.t.iloc[0]].Propofol.sum() / p.weight,
                }
            )
    S = pd.DataFrame(sens).set_index("rid")
    F = pd.DataFrame(feats).T.loc[S.index]
    yv = S.ce_loc.to_numpy()
    D = S[["age", "male", "bmi", "asa"]].to_numpy(float)
    E = F.to_numpy(float)
    print(
        f"# {len(S)} recordings: Ce at first LOC mean {yv.mean():.2f} +/- {yv.std():.2f} ug/mL "
        f"(range {yv.min():.2f}-{yv.max():.2f}); dose to LOC {S.dose_loc.mean():.2f} mg/kg"
    )
    r_d, r_e, r_de = B.loo_r2(D, yv), B.loo_r2(E, yv), B.loo_r2(np.column_stack([D, E]), yv)
    rng = np.random.default_rng(0)
    null = [B.loo_r2(np.column_stack([D, E[rng.permutation(len(E))]]), yv) - r_d for _ in range(500)]
    pg = (1 + np.sum(np.array(null) >= r_de - r_d)) / 501
    print(
        f"  LOO R2: demographics {r_d:+.3f}; pre-sedation EEG {r_e:+.3f}; both {r_de:+.3f} "
        f"(gain over demographics {r_de - r_d:+.3f}, permutation p {pg:.3f})"
    )
    for c in ("age", "bmi", "asa"):
        r = stats.spearmanr(S[c], yv)
        print(f"  Spearman Ce_LOC ~ {c}: {r.statistic:+.2f} (p {r.pvalue:.3f})")


if __name__ == "__main__":
    main()
