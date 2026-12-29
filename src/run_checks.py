from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import run_benchmark as B
from paths import BENCH_DIR, CACHE_DIR, FEATURES_DIR, FIG_DIR, RESULTS_DIR

PKC = ["ce", "dce", "t_bolus", "cum"]


def soc_at(ev: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    soc = ev[ev.SOC.notna()].sort_values("t")
    st = np.ones(len(t))
    for tt, v in zip(soc.t, soc.SOC, strict=True):
        st[t >= tt] = v
    return st


def cmd_nextsoc(h: float = 30.0) -> None:
    C = B.load_cohort("schnider")
    rows = []
    for rid, c in C.items():
        tmax = c["grid"].t.max()
        t = np.arange(c["first_bolus"], tmax - h, 15.0)
        rows.append(
            pd.DataFrame(
                {"rid": rid, "t": t, "now": soc_at(c["events"], t), "next": soc_at(c["events"], t + h)}
            )
        )
    S = pd.concat(rows, ignore_index=True)
    D, fam = B.features(C, S.drop(columns=["now", "next"]).assign(t_to=np.nan, ep=""), None)
    D["now"], D["next"] = S.now.to_numpy(), S.next.to_numpy()
    y = (D.next == 0).astype(int).to_numpy()
    now_unc = (D.now == 0).astype(int).to_numpy()
    change = (D.next != D.now).astype(int).to_numpy()
    g = D.rid.to_numpy()
    print(
        f"# next SoC (+{h:.0f} s): {len(D)} samples in {D.rid.nunique()} recordings; "
        f"unconscious next {y.mean():.2f}; change within {h:.0f} s {change.mean():.3f} "
        f"({change.sum()} samples)",
        flush=True,
    )
    peeg = fam["peeg_abs"] + fam["demo"]
    specs = {
        "pEEG + demographics (RF, Garbe-like)": ("rf", peeg),
        "PK (logistic)": ("lr", PKC),
        "persistence + PK (logistic)": ("lr", ["now", *PKC]),
        "persistence + pEEG + demographics (RF)": ("rf", ["now", *peeg]),
        "persistence + PK + pEEG + demographics (RF)": ("rf", ["now", *PKC, *peeg]),
        "persistence + PK + depth + pEEG (logistic)": ("lr", ["now", *PKC, "level", *fam["peeg_abs"]]),
    }
    P = {}
    for name, (kind, cols) in specs.items():
        X = D[cols].to_numpy(float)
        p = np.zeros(len(y))
        for tr, te in GroupKFold(10).split(X, y, g):
            if kind == "rf":
                m = RandomForestClassifier(250, min_samples_leaf=5, n_jobs=8, random_state=0)
            else:
                m = B._clf(0.1)
            p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        P[name] = p
    pr = y.mean()
    rows = [
        {
            "model": "dummy (stratified)",
            "accuracy": pr**2 + (1 - pr) ** 2,
            "auc": 0.5,
            "change_auc": 0.5,
            "acc_on_changes": np.nan,
        },
        {
            "model": "persistence (current SoC)",
            "accuracy": (now_unc == y).mean(),
            "auc": roc_auc_score(y, now_unc),
            "change_auc": 0.5,
            "acc_on_changes": 0.0,
        },
    ]
    for name, p in P.items():
        pc = np.where(now_unc == 1, 1 - p, p)
        pred = (p >= 0.5).astype(int)
        rows.append(
            {
                "model": name,
                "accuracy": (pred == y).mean(),
                "auc": roc_auc_score(y, p),
                "change_auc": roc_auc_score(change, pc),
                "acc_on_changes": (pred[change == 1] == y[change == 1]).mean(),
            }
        )
    base, full = P["persistence + PK (logistic)"], P["persistence + PK + depth + pEEG (logistic)"]
    pc0, pc1 = (np.where(now_unc == 1, 1 - q, q) for q in (base, full))
    lo, hi, _ = B.boot_gain(change, pc0, pc1, g)
    R = pd.DataFrame(rows)
    print(R.round(3).to_string(index=False))
    print(
        f"# change AUC gain of depth + pEEG over persistence + PK: "
        f"{roc_auc_score(change, pc1) - roc_auc_score(change, pc0):+.3f} [{lo:+.3f}, {hi:+.3f}]"
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    R.to_csv(RESULTS_DIR / "check_nextsoc.csv", index=False)


def cmd_aligned() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = []
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), sharex="col")
    for row, target in enumerate(("loc", "roc")):
        D = pd.read_parquet(BENCH_DIR / f"samples_{target}_schnider.parquet")
        g = D.rid.to_numpy()
        pkc = B.pk_cols(target)
        X = D[pkc].to_numpy(float)
        for col in ("ews_var", "ews_ac1", "level"):
            yv = D[col].to_numpy(float)
            yv = np.log(yv + 1e-12) if col == "ews_var" else yv
            res = yv - B.loro(X, yv, g, "reg", tune=False)
            D[f"{col}_raw"], D[f"{col}_adj"] = (yv - yv.mean()) / yv.std(), res / yv.std()
        D["ce_z"] = (D.ce - D.ce.mean()) / D.ce.std()
        bins = np.arange(0, 451, 30)
        D["bin"] = pd.cut(D.t_to, bins)
        for j, (col, lab) in enumerate(
            (
                ("ews_var", "Variance of depth (log)"),
                ("ews_ac1", "Lag-1 autocorrelation"),
                ("level", "EEG depth score"),
            )
        ):
            a = axs[row, j]
            for kind, color, ls in (("raw", "#0969da", "-"), ("adj", "#bc4c00", "-")):
                m = (
                    D.groupby(["bin", "ep"], observed=True)[f"{col}_{kind}"]
                    .mean()
                    .groupby(level=0, observed=True)
                    .agg(["mean", "sem"])
                )
                x = [iv.mid for iv in m.index]
                a.errorbar(
                    x,
                    m["mean"],
                    1.96 * m["sem"],
                    color=color,
                    ls=ls,
                    marker="o",
                    ms=2.5,
                    label="raw" if kind == "raw" else "after removing PK",
                )
            m = (
                D.groupby(["bin", "ep"], observed=True)
                .ce_z.mean()
                .groupby(level=0, observed=True)
                .mean()
            )
            a.plot([iv.mid for iv in m.index], m, color="#6e7781", ls=":", label="Ce (z)")
            a.axhline(0, color="#d8dee4", lw=0.8)
            a.set_title(f"{target.upper()}: {lab}", fontsize=9, loc="left")
            if row == 1:
                a.set_xlabel("Time to the mark (s)")
            if j == 0:
                a.set_ylabel("z-score")
            for kind in ("raw", "adj"):
                taus = []
                for _, e in D.groupby("ep"):
                    if len(e) >= 6:
                        taus.append(stats.kendalltau(-e.t_to, e[f"{col}_{kind}"]).statistic)
                taus = np.array(taus)
                w = stats.wilcoxon(taus[~np.isnan(taus)])
                out.append(
                    {
                        "target": target,
                        "indicator": col,
                        "version": kind,
                        "n_episodes": int(np.sum(~np.isnan(taus))),
                        "median_tau": np.nanmedian(taus),
                        "frac_positive": np.nanmean(taus > 0),
                        "wilcoxon_p": w.pvalue,
                    }
                )
        taus = [
            stats.kendalltau(-e.t_to, e.ce).statistic for _, e in D.groupby("ep") if len(e) >= 6
        ]
        out.append(
            {
                "target": target,
                "indicator": "ce",
                "version": "raw",
                "n_episodes": len(taus),
                "median_tau": np.nanmedian(taus),
                "frac_positive": np.nanmean(np.array(taus) > 0),
                "wilcoxon_p": stats.wilcoxon(np.array(taus)[~np.isnan(taus)]).pvalue,
            }
        )
    for j in range(3):
        axs[0, j].invert_xaxis()
    axs[0, 2].legend(fontsize=7.5, loc="best", frameon=False)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "dosei_aligned_ews.png", dpi=300)
    plt.close(fig)
    R = pd.DataFrame(out)
    print(R.round(4).to_string(index=False))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    R.to_csv(RESULTS_DIR / "check_aligned.csv", index=False)


def gains(D: pd.DataFrame, y: np.ndarray, base: list[str], fams: dict, label: str) -> list[dict]:
    g = D.rid.to_numpy()
    p0 = B.loro(D[base].to_numpy(float), y, g)
    a0 = roc_auc_score(y, p0)
    rows = [{"setting": label, "added": "-", "auc": a0, "gain": 0.0, "lo": np.nan, "hi": np.nan}]
    print(
        f"## {label}: {len(D)} samples, {D.ep.nunique()} episodes, {D.rid.nunique()} "
        f"recordings, event rate {y.mean():.2f}; baseline AUC {a0:.3f}",
        flush=True,
    )
    for name, cols in fams.items():
        p1 = B.loro(D[base + cols].to_numpy(float), y, g)
        lo, hi, _ = B.boot_gain(y, p0, p1, g)
        a1 = roc_auc_score(y, p1)
        rows.append(
            {"setting": label, "added": name, "auc": a1, "gain": a1 - a0, "lo": lo, "hi": hi}
        )
        print(f"  + {name}: {a1:.3f} ({a1 - a0:+.3f} [{lo:+.3f}, {hi:+.3f}])", flush=True)
    return rows


def cmd_titration() -> None:
    rows = []
    for target in ("loc", "roc"):
        D = pd.read_parquet(BENCH_DIR / f"samples_{target}_schnider.parquet")
        n2, mg2 = np.zeros(len(D)), np.zeros(len(D))
        for rid, idx in D.groupby("rid").groups.items():
            ev = pd.read_parquet(FEATURES_DIR / f"{rid}_events.parquet")
            bol = ev[ev.Propofol.notna()]
            t = D.loc[idx, "t"].to_numpy()
            w = (bol.t.to_numpy()[None, :] <= t[:, None]) & (
                bol.t.to_numpy()[None, :] > t[:, None] - 120
            )
            n2[idx] = w.sum(1)
            mg2[idx] = (w * bol.Propofol.to_numpy()[None, :]).sum(1)
        D["n_bol2"], D["mg_bol2"] = n2, mg2
        y = (D.t_to <= 60).astype(int).to_numpy()
        pk = B.pk_cols(target)
        fam = {
            "depth": ["level"],
            "CNN": [c for c in D.columns if c.startswith("cnn_")],
            "pEEG abs": [c for c in D.columns if c.startswith("a_")],
            "EWS": ["ews_var", "ews_ac1"],
        }
        ext = [*pk, "cum", "n_bol2", "mg_bol2"]
        rows += gains(D, y, pk, fam, f"{target}: PK (main)")
        rows += gains(D, y, ext, fam, f"{target}: PK + dose history")
        if target == "loc":
            first = (D.t - D.t_ep) == 0
            Df = D[first].reset_index(drop=True)
            rows += gains(Df, y[first.to_numpy()], pk, fam, "loc: first LOC of each sedation, PK")
        else:
            quiet = (D.n_bol2 == 0).to_numpy()
            Dq = D[quiet].reset_index(drop=True)
            rows += gains(Dq, y[quiet], pk, fam, "roc: no bolus in the last 2 min, PK")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "check_titration.csv", index=False)


def outer_folds() -> dict[str, int]:
    rids = sorted(f.stem.replace("_eeg", "") for f in CACHE_DIR.glob("10-*_eeg.npz"))
    return {
        rids[i]: k
        for k, (_, te) in enumerate(GroupKFold(10).split(rids, groups=rids))
        for i in te
    }


def cmd_nested_cnn(epochs: int = 8, seed: int = 0) -> None:
    import torch
    import train_cnn as N

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = N.load()
    fold = outer_folds()
    rids = sorted(data)
    for k in range(10):
        dst = BENCH_DIR / "cnn_nested" / f"k{k}"
        if dst.exists() and len(list(dst.glob("*.parquet"))) == len(rids):
            print(f"# outer fold {k}: exists", flush=True)
            continue
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        trr = [r for r in rids if fold[r] != k]
        ter = [r for r in rids if fold[r] == k]
        pw = N.pos_weight({r: data[r] for r in trr}, dev)
        scores = N.fit_predict(data, trr, ter, epochs, rng, dev, pw, log=f"outer {k} full")
        for itr, ite in GroupKFold(5).split(trr, groups=trr):
            a, b = [trr[i] for i in itr], [trr[i] for i in ite]
            scores.update(N.fit_predict(data, a, b, epochs, rng, dev, pw, log=f"outer {k} inner"))
        for r in rids:
            pd.DataFrame(
                {
                    "t": data[r]["te"],
                    "cnn_soc": scores[r][:, 0],
                    "cnn_loc": scores[r][:, 1],
                    "cnn_roc": scores[r][:, 2],
                }
            ).to_parquet(dst / f"{r}.parquet")
        print(
            f"# outer fold {k}: {len(trr)} train, {len(ter)} test ({time.time() - t0:.0f} s)",
            flush=True,
        )


def depth_tables(C: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for rid, c in C.items():
        e = c["e33"]
        ec = [x for x in e.columns if x.startswith("e") and x[1:].isdigit()]
        out[rid] = (e[ec].to_numpy(), (soc_at(c["events"], e.t.to_numpy()) == 0).astype(int))
    return out


def depth_nested(T: dict, train: list[str], test: list[str]) -> dict[str, np.ndarray]:
    X = np.vstack([T[r][0] for r in train])
    y = np.concatenate([T[r][1] for r in train])
    g = np.concatenate([np.full(len(T[r][1]), r) for r in train])
    s = np.zeros(len(y))
    for tr, te in GroupKFold(10).split(X, y, g):
        s[te] = LogisticRegression(C=0.1, max_iter=3000).fit(X[tr], y[tr]).decision_function(X[te])
    out = {r: s[g == r] for r in train}
    m = LogisticRegression(C=0.1, max_iter=3000).fit(X, y)
    out.update({r: m.decision_function(T[r][0]) for r in test})
    return out


def fit_tuned(Xtr, ytr, gtr, Xte, kind):
    grid = list(B.CS if kind == "clf" else B.ALPHAS)
    score = np.zeros(len(grid))
    for itr, ite in GroupKFold(5).split(Xtr, ytr, gtr):
        for j, h in enumerate(grid):
            if kind == "clf":
                q = B._clf(h).fit(Xtr[itr], ytr[itr]).predict_proba(Xtr[ite])[:, 1]
                score[j] += roc_auc_score(ytr[ite], q) if len(set(ytr[ite])) > 1 else 0.5
            else:
                q = B._reg(h).fit(Xtr[itr], ytr[itr]).predict(Xtr[ite])
                score[j] += stats.spearmanr(q, ytr[ite]).statistic
    h = grid[int(np.argmax(score))]
    m = (B._clf(h) if kind == "clf" else B._reg(h)).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1] if kind == "clf" else m.predict(Xte)


def cmd_nested_eval() -> None:
    C = B.load_cohort("schnider")
    T = depth_tables(C)
    fold = outer_folds()
    cohort = sorted(C)
    S = {t: B.samples(C, t) for t in ("loc", "roc", "moaas")}
    leaky = {t: B.features(C, S[t], B.load_cnn())[0] for t in S}
    preds: dict = {t: {"nested": {}, "leaky": {}} for t in S}
    for k in range(10):
        t0 = time.time()
        train = [r for r in cohort if fold[r] != k]
        test = [r for r in cohort if fold[r] == k]
        if not test:
            continue
        dn = depth_nested(T, train, test)
        C2 = {r: {**C[r], "e33": C[r]["e33"].assign(depth=dn[r])} for r in cohort}
        cnn = B.load_cnn(f"cnn_nested/k{k}")
        for tgt in S:
            Dn, fam = B.features(C2, S[tgt], cnn)
            kind = "reg" if tgt == "moaas" else "clf"
            pk = B.pk_cols(tgt)
            specs = {
                "pk": pk,
                "pk+level": [*pk, "level"],
                "pk+cnn": pk + fam["cnn"],
                "pk+level+cnn": [*pk, "level", *fam["cnn"]],
            }
            for ver, D in (("nested", Dn), ("leaky", leaky[tgt])):
                y = (D.moaas if kind == "reg" else (D.t_to <= 60).astype(int)).to_numpy()
                g = D.rid.to_numpy()
                tr, te = ~np.isin(g, test), np.isin(g, test)
                for name, cols in specs.items():
                    X = D[cols].to_numpy(float)
                    p = fit_tuned(X[tr], y[tr], g[tr], X[te], kind)
                    preds[tgt][ver].setdefault(name, pd.Series(dtype=float))
                    preds[tgt][ver][name] = pd.concat(
                        [preds[tgt][ver][name], pd.Series(p, index=np.flatnonzero(te))]
                    )
        print(
            f"# outer fold {k}: {len(test)} test recordings ({time.time() - t0:.0f} s)",
            flush=True,
        )
    rows = []
    for tgt in S:
        D = leaky[tgt]
        kind = "reg" if tgt == "moaas" else "clf"
        y = (D.moaas if kind == "reg" else (D.t_to <= 60).astype(int)).to_numpy()
        g = D.rid.to_numpy()
        f = B.metric(kind)
        for ver in ("leaky", "nested"):
            P = {n: s.sort_index().to_numpy() for n, s in preds[tgt][ver].items()}
            for n, p in P.items():
                row = {"target": tgt, "version": ver, "model": n, "metric": f(y, p)}
                if n != "pk":
                    for base in ("pk", "pk+level") if n == "pk+level+cnn" else ("pk",):
                        lo, hi, _ = B.boot_gain(y, P[base], p, g, kind)
                        row[f"gain_vs_{base}"] = f(y, p) - f(y, P[base])
                        row[f"lo_vs_{base}"], row[f"hi_vs_{base}"] = lo, hi
                if kind == "reg":
                    w = [
                        stats.spearmanr(p[g == r], y[g == r]).statistic
                        for r in np.unique(g)
                        if (g == r).sum() >= 8 and len(np.unique(y[g == r])) >= 2
                    ]
                    row["within_rho"] = np.nanmean(w)
                rows.append(row)
                print(
                    {k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in row.items()},
                    flush=True,
                )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "check_nested.csv", index=False)


def main() -> None:
    cmd = sys.argv[1]
    {
        "nextsoc": cmd_nextsoc,
        "aligned": cmd_aligned,
        "titration": cmd_titration,
        "nested-cnn": cmd_nested_cnn,
        "nested-eval": cmd_nested_eval,
    }[cmd]()


if __name__ == "__main__":
    main()
