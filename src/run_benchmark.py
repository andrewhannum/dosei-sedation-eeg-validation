from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import linalg, signal, stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paths import BENCH_DIR, CACHE_DIR, DATA_DIR, FEATURES_DIR, FIG_DIR, RESULTS_DIR

CS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def pk_rates(model: str, age: float, weight: float, height: float, male: bool) -> dict:
    if model == "schnider":
        lbm = (
            1.1 * weight - 128 * (weight / height) ** 2
            if male
            else 1.07 * weight - 148 * (weight / height) ** 2
        )
        v1, v2, v3 = 4.27, 18.9 - 0.391 * (age - 53), 238.0
        cl1 = 1.89 + 0.0456 * (weight - 77) - 0.0681 * (lbm - 59) + 0.0264 * (height - 177)
        q2, q3 = 1.29 - 0.024 * (age - 53), 0.836
        ke0 = 0.456
    elif model == "eleveld":
        th = [
            None,
            6.28,
            25.5,
            273.0,
            1.79,
            1.75,
            1.11,
            0.191,
            42.3,
            9.06,
            -0.0156,
            -0.00286,
            33.6,
            -0.0138,
            68.3,
            2.10,
            1.30,
            1.42,
            0.68,
        ]

        def fsig(x: float, c50: float, g: float) -> float:
            return x**g / (c50**g + x**g)

        def ffm(m: bool, w: float, a: float, bmi: float) -> float:
            if m:
                return (0.88 + 0.12 / (1 + (a / 13.4) ** -12.7)) * 9270 * w / (6680 + 216 * bmi)
            return (1.11 - 0.11 / (1 + (a / 7.1) ** -1.1)) * 9270 * w / (8780 + 244 * bmi)

        pma_w, pma_ref = (age + 40 / 52) * 52, (35 + 40 / 52) * 52
        bmi = weight / (height / 100) ** 2
        v1 = th[1] * fsig(weight, th[12], 1) / fsig(70, th[12], 1)
        v2 = th[2] * weight / 70 * np.exp(th[10] * (age - 35))
        v3 = th[3] * ffm(male, weight, age, bmi) / ffm(True, 70, 35, 70 / 1.7**2)
        cl1 = (
            (th[4] if male else th[15])
            * (weight / 70) ** 0.75
            * fsig(pma_w, th[8], th[9])
            / fsig(pma_ref, th[8], th[9])
        )
        q2 = th[5] * (v2 / th[2]) ** 0.75 * (1 + th[16] * (1 - fsig(pma_w, th[14], 1)))
        q3 = th[6] * (v3 / th[3]) ** 0.75 * fsig(pma_w, th[14], 1) / fsig(pma_ref, th[14], 1)
        ke0 = 0.146 * (weight / 70) ** -0.25
    else:
        raise ValueError(model)
    return {
        "v1": v1,
        "k10": cl1 / v1,
        "k12": q2 / v1,
        "k13": q3 / v1,
        "k21": q2 / v2,
        "k31": q3 / v3,
        "ke0": ke0,
    }


def simulate_ce(n_s: int, bolus_t: np.ndarray, bolus_mg: np.ndarray, r: dict) -> np.ndarray:
    A = np.array(
        [
            [-(r["k10"] + r["k12"] + r["k13"]), r["k21"], r["k31"], 0],
            [r["k12"], -r["k21"], 0, 0],
            [r["k13"], 0, -r["k31"], 0],
            [r["ke0"] / r["v1"], 0, 0, -r["ke0"]],
        ]
    )
    Phi = linalg.expm(A / 60)
    dose = np.zeros(n_s)
    for bt, mg in zip(bolus_t, bolus_mg, strict=True):
        if 0 <= bt < n_s:
            dose[int(bt)] += mg
    z = np.zeros(4)
    ce = np.zeros(n_s)
    for i in range(n_s):
        z[0] += dose[i]
        z = Phi @ z
        ce[i] = z[3]
    return ce


def static() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "static" / "static" / "DOSE-I_static_data.csv").set_index("ID")


def depth_trace(recs: list[str]) -> dict[str, pd.DataFrame]:
    Z, Y, G, T = [], [], [], []
    for rid in recs:
        w = pd.read_parquet(FEATURES_DIR / f"{rid}.parquet")
        ev = pd.read_parquet(FEATURES_DIR / f"{rid}_events.parquet")
        fc = [c for c in w.columns if c.startswith("f")]
        b0 = ev[ev.Propofol.notna()].t.min()
        base = w[w.t < b0]
        z = ((w[fc] - base[fc].mean()) / (base[fc].std() + 1e-9)).clip(-10, 10).fillna(0)
        soc = ev[ev.SOC.notna()].sort_values("t")
        st = np.ones(len(w))
        for tt, v in zip(soc.t, soc.SOC, strict=True):
            st[w.t.to_numpy() >= tt] = v
        Z.append(z.to_numpy())
        Y.append((st == 0).astype(int))
        G.append(np.full(len(w), rid))
        T.append(w.t.to_numpy())
    X, y, g = np.vstack(Z), np.concatenate(Y), np.concatenate(G)
    tr_ = np.zeros(len(y))
    for tr, te in GroupKFold(10).split(X, y, g):
        m = LogisticRegression(C=0.1, max_iter=3000).fit(X[tr], y[tr])
        tr_[te] = m.decision_function(X[te])
    out = {}
    for i, rid in enumerate(recs):
        d = pd.DataFrame(Z[i], columns=[f"e{j}" for j in range(Z[i].shape[1])])
        d["t"], d["depth"] = T[i], tr_[g == rid]
        out[rid] = d
    return out


def load_cohort(pk: str) -> dict:
    st = static()
    recs = []
    for f in sorted(FEATURES_DIR.glob("10-*_events.parquet")):
        rid = f.stem.replace("_events", "")
        ev = pd.read_parquet(f)
        bol = ev[ev.Propofol.notna()]
        sid = int(rid.split("-")[1])
        if bol.empty or sid not in st.index or not (CACHE_DIR / f"{rid}_peeg.parquet").exists():
            continue
        w = pd.read_parquet(FEATURES_DIR / f"{rid}.parquet", columns=["t"])
        if (w.t < bol.t.min()).sum() < 20:
            continue
        recs.append(rid)
    dt = depth_trace(recs)
    C = {}
    for rid in recs:
        ev = pd.read_parquet(FEATURES_DIR / f"{rid}_events.parquet")
        p = st.loc[int(rid.split("-")[1])]
        bol = ev[ev.Propofol.notna()].sort_values("t")
        e = dt[rid]
        n = int(np.ceil(e.t.max())) + 1
        r = pk_rates(pk, float(p.age), float(p.weight), float(p.height), p.sex == "male")
        ce = simulate_ce(n, bol.t.to_numpy(), bol.Propofol.to_numpy(), r)
        sec = np.arange(n)
        last_b = np.full(n, np.nan)
        bi = np.searchsorted(bol.t.to_numpy(), sec, side="right") - 1
        last_b[bi >= 0] = sec[bi >= 0] - bol.t.to_numpy()[bi[bi >= 0]]
        g = pd.DataFrame({"t": sec, "ce": ce})
        g["dce"] = (ce - np.concatenate([np.zeros(30), ce[:-30]])) * 2
        g["t_bolus"] = np.nan_to_num(last_b, nan=sec)
        g["cum"] = np.interp(sec, bol.t, bol.Propofol.cumsum(), left=0) / float(p.weight)
        pe = pd.read_parquet(CACHE_DIR / f"{rid}_peeg.parquet")
        b0 = bol.t.min()
        pc = [c for c in pe.columns if c != "t"]
        base = pe[pe.t < b0][pc]
        pz = (pe[pc] - base.median()) / (base.std() + 1e-9)
        C[rid] = {
            "grid": g,
            "events": ev,
            "static": p,
            "e33": e,
            "peeg": pd.concat([pz.add_prefix("z_"), pe[pc].add_prefix("a_"), pe.t], axis=1),
            "first_bolus": b0,
        }
    return C


def at_times(df: pd.DataFrame, cols: list[str], t: np.ndarray, span: float = 30.0) -> np.ndarray:
    tt = df.t.to_numpy()
    X = df[cols].to_numpy(float)
    out = np.full((len(t), len(cols)), np.nan)
    hi = np.searchsorted(tt, t, side="right")
    lo = np.searchsorted(tt, t - span, side="right")
    for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
        if b > a:
            out[i] = np.nanmedian(X[a:b], axis=0)
    return out


def ews(depth: pd.DataFrame, t: np.ndarray, span: float = 120.0) -> np.ndarray:
    tt, x = depth.t.to_numpy(), depth.depth.to_numpy()
    out = np.full((len(t), 2), np.nan)
    for i, ti in enumerate(t):
        s = x[(tt > ti - span) & (tt <= ti)]
        if len(s) >= 30:
            s = signal.detrend(s)
            out[i] = s.var(), np.corrcoef(s[1:], s[:-1])[0, 1]
    return out


def samples(C: dict, target: str) -> pd.DataFrame:
    rows = []
    for rid, c in C.items():
        ev = c["events"]
        soc = ev[ev.SOC.notna()].sort_values("t")
        if target in ("loc", "roc"):
            prev, k = (0.0 if target == "loc" else None), 0
            for tt, v in zip(soc.t, soc.SOC, strict=True):
                want = 0 if target == "loc" else 1
                if v == want and prev is not None and tt - prev >= 120:
                    ts = np.arange(prev + 120, tt - 15 + 1e-9, 15.0)
                    rows.append(
                        pd.DataFrame(
                            {"rid": rid, "ep": f"{rid}#{k}", "t": ts, "t_to": tt - ts, "t_ep": ts - prev}
                        )
                    )
                    k += 1
                prev = tt if v != want else None
        else:
            m = ev[ev.MOAAS.notna() & (ev.t > c["first_bolus"])]
            ts = m.t.to_numpy() - 15
            ok = ts > 0
            rows.append(pd.DataFrame({"rid": rid, "t": ts[ok], "moaas": m.MOAAS.to_numpy()[ok]}))
    return pd.concat(rows, ignore_index=True)


def features(C: dict, S: pd.DataFrame, cnn: dict | None) -> tuple[pd.DataFrame, dict]:
    parts = []
    fam: dict[str, list[str]] = {}
    for rid, s in S.groupby("rid", sort=False):
        c = C[rid]
        t = s.t.to_numpy()
        cols: dict[str, np.ndarray] = {}
        gi = np.clip(np.floor(t).astype(int), 0, len(c["grid"]) - 1)
        for col in ("ce", "dce", "t_bolus", "cum"):
            cols[col] = c["grid"][col].to_numpy()[gi]
        p = c["static"]
        for k, v in (
            ("age", p.age),
            ("asa", p.ASA),
            ("male", float(p.sex == "male")),
            ("bmi", p.bmi),
        ):
            cols[k] = np.full(len(t), float(v))
        e = c["e33"]
        ec = [x for x in e.columns if x.startswith("e") and x[1:].isdigit()]
        blocks = [
            (ec, at_times(e, ec, t)),
            (["level"], at_times(e, ["depth"], t)),
            (["ews_var", "ews_ac1"], ews(e, t)),
        ]
        pe = c["peeg"]
        zc = [x for x in pe.columns if x.startswith(("z_", "a_"))]
        blocks.append((zc, at_times(pe, zc, t)))
        if cnn is not None and rid in cnn:
            cc = [x for x in cnn[rid].columns if x.startswith("cnn_")]
            blocks.append((cc, at_times(cnn[rid], cc, t, span=3.0)))
        for names, arr in blocks:
            for j, k in enumerate(names):
                cols[k] = arr[:, j]
        parts.append(pd.concat([s.reset_index(drop=True), pd.DataFrame(cols)], axis=1))
    D = pd.concat(parts, ignore_index=True)
    fam["level"] = ["level"]
    fam["demo"] = ["age", "asa", "male", "bmi"]
    fam["e33"] = [x for x in D.columns if x.startswith("e") and x[1:].isdigit()]
    fam["peeg"] = [x for x in D.columns if x.startswith("z_")]
    fam["peeg_abs"] = [x for x in D.columns if x.startswith("a_")]
    fam["ews"] = ["ews_var", "ews_ac1"]
    fam["cnn"] = [x for x in D.columns if x.startswith("cnn_")]
    fill = fam["e33"] + fam["peeg"] + fam["peeg_abs"] + fam["ews"] + fam["cnn"] + ["level"]
    D[fill] = D.groupby("rid")[fill].ffill()
    for col in fill:
        D[col] = D[col].fillna(D[col].median())
    D[fam["peeg"]] = D[fam["peeg"]].clip(-10, 10)
    return D, fam


def _clf(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def _reg(a: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=a))


def loro(
    X: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    kind: str = "clf",
    tune: bool = True,
    learner: str = "linear",
) -> np.ndarray:
    if learner == "gbm":
        def mk():
            if kind == "clf":
                return HistGradientBoostingClassifier(
                    max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40
                )
            return HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40
            )
        grid = [None]
    else:
        grid = list(CS if kind == "clf" else ALPHAS) if tune else [1.0 if kind == "clf" else 10.0]
        mk = None
    p = np.zeros(len(y))
    for r in np.unique(g):
        tr = g != r
        Xt, yt, gt = X[tr], y[tr], g[tr]
        if learner == "gbm":
            m = mk()
        elif len(grid) == 1:
            m = _clf(grid[0]) if kind == "clf" else _reg(grid[0])
        else:
            score = np.zeros(len(grid))
            for itr, ite in GroupKFold(5).split(Xt, yt, gt):
                for j, h in enumerate(grid):
                    if kind == "clf":
                        q = _clf(h).fit(Xt[itr], yt[itr]).predict_proba(Xt[ite])[:, 1]
                        score[j] += roc_auc_score(yt[ite], q) if len(set(yt[ite])) > 1 else 0.5
                    else:
                        q = _reg(h).fit(Xt[itr], yt[itr]).predict(Xt[ite])
                        score[j] += stats.spearmanr(q, yt[ite]).statistic
            h = grid[int(np.argmax(score))]
            m = _clf(h) if kind == "clf" else _reg(h)
        m.fit(Xt, yt)
        p[~tr] = m.predict_proba(X[~tr])[:, 1] if kind == "clf" else m.predict(X[~tr])
    return p


def metric(kind: str):
    if kind == "clf":
        return roc_auc_score
    return lambda y, p: stats.spearmanr(y, p).statistic


def smith_pk(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(y)
    ys, ps = y[order], p[order]
    conc = disc = ties_p = 0
    for i in range(len(ys)):
        m = ys > ys[i]
        if not np.any(m):
            continue
        diff = ps[m] - ps[i]
        conc += int(np.sum(diff > 0))
        disc += int(np.sum(diff < 0))
        ties_p += int(np.sum(diff == 0))
    tot = conc + disc + ties_p
    return (conc + 0.5 * ties_p) / tot if tot > 0 else np.nan


def boot_gain(y, p0, p1, g, kind="clf", n=1000, seed=0) -> tuple[float, float, float]:
    f = metric(kind)
    rng = np.random.default_rng(seed)
    subs = np.unique(g)
    idx = {s: np.flatnonzero(g == s) for s in subs}
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
        if kind == "clf" and y[ii].min() == y[ii].max():
            continue
        out.append(f(y[ii], p1[ii]) - f(y[ii], p0[ii]))
    out = np.array(out)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float((out <= 0).mean())


def pk_cols(target: str) -> list[str]:
    return ["ce", "dce", "t_bolus"] + ([] if target == "moaas" else ["t_ep"])


def evaluate(
    D: pd.DataFrame,
    fam: dict,
    target: str,
    learners=("linear",),
    only: list[str] | None = None,
    hor: float = 60.0,
) -> pd.DataFrame:
    kind = "clf" if target in ("loc", "roc") else "reg"
    y = ((D.t_to <= hor).astype(int) if kind == "clf" else D.moaas).to_numpy()
    g = D.rid.to_numpy()
    f = metric(kind)
    pk = pk_cols(target)
    bases = {"pk": pk, "pk+level": [*pk, "level"]}
    fams = {k: v for k, v in fam.items() if v and (only is None or k in only)}
    res = []
    preds = {}
    for learner in learners:
        for bname, bcols in bases.items():
            key0 = (learner, bname)
            if key0 not in preds:
                preds[key0] = loro(D[bcols].to_numpy(float), y, g, kind, learner=learner)
            p0 = preds[key0]
            print(f"  [{learner}] baseline {bname}: {f(y, p0):.3f}", flush=True)
            res.append(
                {
                    "target": target,
                    "learner": learner,
                    "baseline": bname,
                    "added": "-",
                    "metric": f(y, p0),
                    "gain": 0.0,
                    "lo": np.nan,
                    "hi": np.nan,
                    "p_le0": np.nan,
                }
            )
            for fname, fcols in fams.items():
                if bname == "pk+level" and fname in ("demo", "level"):
                    continue
                p1 = loro(D[bcols + fcols].to_numpy(float), y, g, kind, learner=learner)
                lo, hi, pl = boot_gain(y, p0, p1, g, kind)
                res.append(
                    {
                        "target": target,
                        "learner": learner,
                        "baseline": bname,
                        "added": fname,
                        "metric": f(y, p1),
                        "gain": f(y, p1) - f(y, p0),
                        "lo": lo,
                        "hi": hi,
                        "p_le0": pl,
                    }
                )
                print(
                    f"  [{learner}] {bname} + {fname}: {f(y, p1):.3f} (gain "
                    f"{f(y, p1) - f(y, p0):+.3f}, 95 % [{lo:+.3f}, {hi:+.3f}])",
                    flush=True,
                )
        for fname, fcols in fams.items():
            p = loro(D[fcols].to_numpy(float), y, g, kind, learner=learner)
            res.append(
                {
                    "target": target,
                    "learner": learner,
                    "baseline": "none",
                    "added": fname,
                    "metric": f(y, p),
                    "gain": np.nan,
                    "lo": np.nan,
                    "hi": np.nan,
                    "p_le0": np.nan,
                }
            )
            print(f"  [{learner}] {fname} alone: {f(y, p):.3f}", flush=True)
    return pd.DataFrame(res)


def load_cnn(name: str = "cnn_scores") -> dict | None:
    d = BENCH_DIR / name
    if not d.exists():
        return None
    return {f.stem: pd.read_parquet(f) for f in d.glob("10-*.parquet")}


def cmd_run(
    pk: str,
    targets: list[str],
    learners: tuple[str, ...],
    only: list[str] | None,
    cnn_dir: str = "cnn_scores",
    hor: float = 60.0,
) -> None:
    C = load_cohort(pk)
    cnn = load_cnn(cnn_dir)
    print(
        f"# cohort: {len(C)} recordings, PK model {pk}, CNN scores "
        f"{'none' if cnn is None else len(cnn)}",
        flush=True,
    )
    allres = []
    for target in targets:
        S = samples(C, target)
        D, fam = features(C, S, cnn)
        sfx = "" if cnn_dir == "cnn_scores" else f"_{cnn_dir}"
        if hor == 60.0:
            D.to_parquet(BENCH_DIR / f"samples_{target}_{pk}{sfx}.parquet")
        if target in ("loc", "roc"):
            y = D.t_to <= hor
            print(
                f"\n## {target}: {len(D)} samples, {D.ep.nunique()} episodes in "
                f"{D.rid.nunique()} recordings, event rate {y.mean():.2f}",
                flush=True,
            )
        else:
            print(
                f"\n## moaas: {len(D)} assessments in {D.rid.nunique()} recordings; "
                f"score counts {D.moaas.value_counts().sort_index().to_dict()}",
                flush=True,
            )
        allres.append(evaluate(D, fam, target, learners, only, hor))
    R = pd.concat(allres, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = (
        ("all" if only is None else "_".join(only))
        + ("" if cnn_dir == "cnn_scores" else f"_{cnn_dir}")
        + ("" if hor == 60.0 else f"_h{hor:.0f}")
    )
    R.to_csv(
        RESULTS_DIR / f"bench_{pk}_{'_'.join(targets)}_{'_'.join(learners)}_{tag}.csv",
        index=False,
    )


def loo_r2(X: np.ndarray, y: np.ndarray) -> float:
    p = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
        p[i] = m.fit(X[tr], y[tr]).predict(X[i : i + 1])[0]
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cmd_clinical(pk: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm

    D = pd.read_parquet(BENCH_DIR / f"samples_loc_{pk}.parquet")
    y = (D.t_to <= 60).astype(int).to_numpy()
    g = D.rid.to_numpy()
    out = {}
    for name, cols in (
        ("pk", pk_cols("loc")),
        ("pk+demo", [*pk_cols("loc"), "age", "asa", "male", "bmi"]),
    ):
        p = loro(D[cols].to_numpy(float), y, g)
        out[name] = p
        print(
            f"# {name}: AUC {roc_auc_score(y, p):.3f}, Brier {np.mean((p - y) ** 2):.4f} "
            f"(event rate {y.mean():.3f}, Brier of the base rate {y.mean() * (1 - y.mean()):.4f})"
        )
        lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        cal = sm.Logit(y, sm.add_constant(lp)).fit(disp=0)
        print(f"  calibration intercept {cal.params[0]:+.3f}, slope {cal.params[1]:.3f}")
        for sens in (0.5, 0.8, 0.9):
            thr = np.quantile(p[y == 1], 1 - sens)
            alarm = p >= thr
            fa = alarm[y == 0].mean()
            leads, hit = [], []
            per_h = alarm[y == 0].sum() / (len(y[y == 0]) * 15 / 3600)
            for _, e in D.assign(a=alarm).groupby("ep"):
                e = e.sort_values("t")
                hit.append(bool(e.a[e.t_to <= 60].any()))
                a = e.a.to_numpy()
                if a[-1]:
                    j = len(a) - 1
                    while j > 0 and a[j - 1]:
                        j -= 1
                    leads.append(e.t_to.to_numpy()[j])
            print(
                f"  sample sensitivity {sens:.0%}: threshold {thr:.3f}; false-alarm fraction of "
                f"non-event samples {fa:.2f} ({per_h:.1f} alarm-samples per conscious hour, "
                f"15 s each); episodes with an alarm in the last 60 s {np.mean(hit):.0%}; "
                f"continuous-alarm lead time median {np.median(leads):.0f} s "
                f"(IQR {np.percentile(leads, 25):.0f}-{np.percentile(leads, 75):.0f}, "
                f"n {len(leads)})"
            )
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    for name, p in out.items():
        q = pd.qcut(p, 10, duplicates="drop")
        cal = pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).mean()
        ax.plot(cal.p, cal.y, "o-", label=name)
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    lim = max(0.7, max(float(np.max(v)) for v in out.values()))
    ax.set(
        xlim=(0, lim),
        ylim=(0, lim),
        xlabel="Predicted P(LOC within 60 s)",
        ylabel="Observed fraction",
        title=f"Calibration ({pk.capitalize()}, deciles)",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"dosei_calibration_loc_{pk}.png", dpi=300)
    plt.close(fig)

    C = load_cohort(pk)
    rows = []
    for rid, c in C.items():
        ev = c["events"]
        loc = ev[ev.SOC == 0].t.min()
        if np.isnan(loc):
            continue
        p = c["static"]
        rows.append(
            {
                "rid": rid,
                "ce_loc": c["grid"].ce.to_numpy()[int(loc)],
                "age": p.age,
                "asa": p.ASA,
                "male": float(p.sex == "male"),
                "bmi": p.bmi,
                "weight": p.weight,
            }
        )
    S = pd.DataFrame(rows)
    yv = S.ce_loc.to_numpy()
    print(
        f"\n# Ce at first LOC ({pk}), {len(S)} recordings: mean {yv.mean():.2f} +/- {yv.std():.2f}, "
        f"CV {yv.std() / yv.mean():.2f}"
    )
    for name, cols in (
        ("age", ["age"]),
        ("asa", ["asa"]),
        ("age+asa", ["age", "asa"]),
        ("all demographics", ["age", "asa", "male", "bmi"]),
    ):
        print(f"  LOO R2 {name}: {loo_r2(S[cols].to_numpy(float), yv):+.3f}")
    for c in ("age", "asa", "bmi"):
        r = stats.spearmanr(S[c], yv)
        print(f"  Spearman Ce_LOC ~ {c}: {r.statistic:+.2f} (p {r.pvalue:.4f})")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    S.to_csv(RESULTS_DIR / f"ce_loc_{pk}.csv", index=False)


def cmd_moaas(pk: str, cnn_dir: str = "cnn_scores") -> None:
    C = load_cohort(pk)
    D, fam = features(C, samples(C, "moaas"), load_cnn(cnn_dir))
    y, g = D.moaas.to_numpy(), D.rid.to_numpy()
    pkc = pk_cols("moaas")
    models = {
        "pk": pkc,
        "pk+level": [*pkc, "level"],
        "pk+peeg_abs": pkc + fam["peeg_abs"],
        "pk+cnn": pkc + fam["cnn"],
        "pk+level+cnn": [*pkc, "level", *fam["cnn"]],
        "cnn alone": fam["cnn"],
        "peeg_abs alone": fam["peeg_abs"],
    }
    P = {k: loro(D[v].to_numpy(float), y, g, "reg") for k, v in models.items()}
    rids = [r for r in np.unique(g) if (g == r).sum() >= 8 and len(np.unique(y[g == r])) >= 2]
    print(
        f"# MOAA/S ({pk}): {len(D)} assessments, {len(np.unique(g))} recordings; "
        f"{len(rids)} recordings with >= 8 assessments and >= 2 distinct scores"
    )

    def within(p: np.ndarray) -> dict[str, float]:
        out = {}
        for r in rids:
            m = g == r
            out[r] = stats.spearmanr(p[m], y[m]).statistic if np.ptp(p[m]) > 0 else 0.0
        return out

    W = {k: within(p) for k, p in P.items()}
    w0 = np.array([W["pk"][r] for r in rids])
    rng = np.random.default_rng(0)
    rows = []
    for k, p in P.items():
        wk = np.array([W[k][r] for r in rids])
        d = wk - w0
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        cut = [roc_auc_score(y <= c, -p) for c in (1, 2, 3, 4)]
        wa = [
            roc_auc_score(y[g == r] <= 2, -p[g == r])
            for r in rids
            if len(np.unique(y[g == r] <= 2)) == 2
        ]
        row = {
            "model": k,
            "pooled_rho": stats.spearmanr(p, y).statistic,
            "pooled_pk": smith_pk(y, p),
            "within_rho_mean": np.nanmean(wk),
            "within_rho_median": np.nanmedian(wk),
            "within_gain": np.nanmean(d),
            "lo": np.percentile(bs, 2.5),
            "hi": np.percentile(bs, 97.5),
            "frac_better": np.mean(d > 0),
            "wilcoxon_p": stats.wilcoxon(d).pvalue if k != "pk" else np.nan,
            "auc_le1": cut[0],
            "auc_le2": cut[1],
            "auc_le3": cut[2],
            "auc_le4": cut[3],
            "within_auc_le2": np.mean(wa),
            "n_within_auc": len(wa),
        }
        rows.append(row)
        print(
            f"  {k}: pooled rho {row['pooled_rho']:.3f}, PK {row['pooled_pk']:.3f}; "
            f"within-patient rho mean {row['within_rho_mean']:.3f} "
            f"(median {row['within_rho_median']:.3f})"
            + (
                ""
                if k == "pk"
                else f", gain over PK {row['within_gain']:+.3f} [{row['lo']:+.3f}, "
                f"{row['hi']:+.3f}], better in {row['frac_better']:.0%} of recordings, "
                f"Wilcoxon p {row['wilcoxon_p']:.2g}"
            )
            + f"; AUC MOAA/S <=1 {cut[0]:.3f}, <=2 {cut[1]:.3f}, <=3 {cut[2]:.3f}, <=4 {cut[3]:.3f}; "
            f"within-patient AUC <=2 {row['within_auc_le2']:.3f} (n {len(wa)})",
            flush=True,
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"moaas_within_{pk}.csv", index=False)


def cmd_pkcheck() -> None:
    st = static()
    rng = np.random.default_rng(0)
    for sid in rng.choice(st.index, 5, replace=False):
        p = st.loc[sid]
        bt, mg = np.array([10.0, 70, 200, 400]), np.array([60.0, 20, 30, 20])
        b = simulate_ce(900, bt, mg, pk_rates("schnider", p.age, p.weight, p.height, p.sex == "male"))
        e = simulate_ce(900, bt, mg, pk_rates("eleveld", p.age, p.weight, p.height, p.sex == "male"))
        print(
            f"ID {sid} age {p.age} {p.weight} kg: Schnider peak {b.max():.2f}, "
            f"Eleveld peak {e.max():.2f}, Ce at 600 s S {b[600]:.2f} E {e[600]:.2f}"
        )
    r = pk_rates("eleveld", 35, 70, 170, True)
    print(
        f"Eleveld reference: V1 {r['v1']:.2f} L, CL {r['k10'] * r['v1']:.2f} L/min, ke0 {r['ke0']:.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pkcheck", "run", "clinical", "moaas"])
    ap.add_argument("--pk", default="schnider")
    ap.add_argument("--targets", default="loc,roc,moaas")
    ap.add_argument("--learners", default="linear")
    ap.add_argument("--families", default=None)
    ap.add_argument("--cnn-dir", default="cnn_scores")
    ap.add_argument("--horizon", type=float, default=60.0)
    a = ap.parse_args()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    if a.cmd == "pkcheck":
        cmd_pkcheck()
    elif a.cmd == "run":
        cmd_run(
            a.pk,
            a.targets.split(","),
            tuple(a.learners.split(",")),
            a.families.split(",") if a.families else None,
            a.cnn_dir,
            a.horizon,
        )
    elif a.cmd == "moaas":
        cmd_moaas(a.pk, a.cnn_dir)
    else:
        cmd_clinical(a.pk)


if __name__ == "__main__":
    main()
