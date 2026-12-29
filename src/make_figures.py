from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paths import FIG_DIR, RESULTS_DIR

BLUE = "#0072B2"
ORANGE = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
GRAY = "#595959"
LIGHT_GRAY = "#D9D9D9"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def load_main_bench() -> tuple[pd.DataFrame, pd.DataFrame]:
    sch = pd.read_csv(RESULTS_DIR / "bench_schnider_loc_roc_moaas_linear_all.csv")
    cnn_path = RESULTS_DIR / "bench_schnider_loc_roc_moaas_linear_cnn.csv"
    if cnn_path.exists():
        sch_cnn = pd.read_csv(cnn_path)
        sch_cnn = sch_cnn[sch_cnn["added"] == "cnn"]
        sch = pd.concat([sch[sch["added"] != "cnn"], sch_cnn], ignore_index=True)
    ele = pd.read_csv(RESULTS_DIR / "bench_eleveld_loc_roc_moaas_linear_all.csv")
    return sch, ele


def make_main_benchmark() -> None:
    sch, ele = load_main_bench()
    rows_pk = [
        ("level", "EEG depth (level)"),
        ("e33", "33 features (e33)"),
        ("peeg", "pEEG (z-scored)"),
        ("peeg_abs", "pEEG (absolute)"),
        ("ews", "Early-warning (ews)"),
        ("cnn", "Raw-EEG CNN"),
        ("demo", "Demographics"),
    ]
    rows_pkl = [
        ("e33", "33 features (e33)"),
        ("peeg", "pEEG (z-scored)"),
        ("peeg_abs", "pEEG (absolute)"),
        ("ews", "Early-warning (ews)"),
        ("cnn", "Raw-EEG CNN"),
    ]
    entries: list[tuple[str, str, str, float]] = []
    y = 0.0
    for fam, label in rows_pk:
        entries.append(("pk", fam, label, y))
        y -= 1.0
    sep_y = y + 0.15
    y -= 1.15
    for fam, label in rows_pkl:
        entries.append(("pk+level", fam, label, y))
        y -= 1.0

    targets = [
        ("loc", "LOC within 60 s\n(Gain in AUC)", (-0.08, 0.06)),
        ("roc", "ROC within 60 s\n(Gain in AUC)", (-0.05, 0.075)),
        ("moaas", "Current MOAA/S\n(Gain in Spearman $\\rho$)", (-0.03, 0.215)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 5.7), sharey=True)
    offset = 0.16

    for ax, (tgt, title, xlim) in zip(axes, targets, strict=True):
        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
        ax.axhline(sep_y, color="#999999", linestyle=":", linewidth=0.9, zorder=1)
        for base, fam, _label, yy in entries:
            for df, col, marker, dy, name in [
                (sch, BLUE, "o", +offset, "Schnider PK"),
                (ele, ORANGE, "D", -offset, "Eleveld PK"),
            ]:
                sub = df[(df.target == tgt) & (df.baseline == base) & (df.added == fam)]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                g, lo, hi = float(r.gain), float(r.lo), float(r.hi)
                ax.errorbar(
                    g,
                    yy + dy,
                    xerr=[[g - lo], [hi - g]],
                    fmt=marker,
                    color=col,
                    markersize=4.6,
                    elinewidth=1.2,
                    capsize=2.2,
                    zorder=3,
                    label=name if (tgt == "loc" and base == "pk" and fam == "level") else None,
                )
        ax.set_title(title, pad=8, fontweight="bold")
        ax.set_xlim(xlim)
        ax.grid(axis="x", color="#ECECEC", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)

    axes[0].set_yticks([e[3] for e in entries])
    axes[0].set_yticklabels([e[2] for e in entries])
    axes[0].set_ylim(entries[-1][3] - 0.7, 1.15)

    for ax in axes:
        ax.text(
            0.02,
            0.985,
            "Added to PK baseline",
            transform=ax.transAxes,
            fontsize=7.8,
            fontstyle="italic",
            color="#444444",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9},
            zorder=4,
        )
        y_min, y_max = ax.get_ylim()
        frac = (sep_y - 0.12 - y_min) / (y_max - y_min)
        ax.text(
            0.02,
            frac,
            "Added to PK + depth baseline",
            transform=ax.transAxes,
            fontsize=7.8,
            fontstyle="italic",
            color="#444444",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9},
            zorder=4,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.54, 1.00),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(FIG_DIR / "dosei_fig_main_benchmark.png")
    plt.close(fig)


def make_moaas_decomp() -> None:
    sch = pd.read_csv(RESULTS_DIR / "moaas_within_schnider.csv").set_index("model")
    ele = pd.read_csv(RESULTS_DIR / "moaas_within_eleveld.csv").set_index("model")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    models = [
        ("peeg_abs alone", "pEEG abs alone", sch.loc["peeg_abs alone"]),
        ("cnn alone", "CNN alone", sch.loc["cnn alone"]),
        ("pk_ele", "Eleveld PK alone", ele.loc["pk"]),
        ("pk_sch", "Schnider PK alone", sch.loc["pk"]),
        ("pk+level", "Schnider PK + depth", sch.loc["pk+level"]),
        ("pk+cnn", "Schnider PK + CNN", sch.loc["pk+cnn"]),
        ("pk+peeg_abs", "Schnider PK + pEEG abs", sch.loc["pk+peeg_abs"]),
        ("pk+level+cnn", "Schnider PK + depth + CNN", sch.loc["pk+level+cnn"]),
    ]
    ys = np.arange(len(models))
    for i, (_key, _lbl, row) in enumerate(models):
        p_rho = float(row["pooled_rho"])
        w_rho = float(row["within_rho_mean"])
        ax1.plot([p_rho, w_rho], [i, i], color="#BBBBBB", linewidth=2.0, zorder=1)
        ax1.scatter(
            p_rho,
            i,
            color=BLUE,
            s=48,
            zorder=3,
            label="Pooled across patients" if i == 0 else None,
        )
        ax1.scatter(
            w_rho,
            i,
            color=ORANGE,
            marker="s",
            s=46,
            zorder=3,
            label="Mean within-patient" if i == 0 else None,
        )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([m[1] for m in models])
    ax1.set_xlabel("Spearman's $\\rho$ with MOAA/S")
    ax1.set_xlim(0.44, 0.70)
    ax1.set_title("(a) Pooled vs. within-patient tracking", fontweight="bold", pad=8)
    ax1.grid(axis="x", color="#ECECEC", linewidth=0.7)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY)

    cuts = [1, 2, 3, 4]
    cut_cols = ["auc_le1", "auc_le2", "auc_le3", "auc_le4"]
    series = [
        ("pk", "Schnider PK alone", GRAY, "--", "o"),
        ("cnn alone", "CNN alone", PURPLE, ":", "^"),
        ("pk+peeg_abs", "Schnider PK + pEEG abs", BLUE, "-", "s"),
        ("pk+level+cnn", "Schnider PK + depth + CNN", TEAL, "-", "D"),
    ]
    for key, lbl, col, ls, mk in series:
        vals = [float(sch.loc[key, c]) for c in cut_cols]
        ax2.plot(
            cuts, vals, color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=5.5, label=lbl
        )

    ax2.set_xticks(cuts)
    ax2.set_xticklabels(
        ["$\\leq 1$\n(Unresponsive)", "$\\leq 2$", "$\\leq 3$", "$\\leq 4$\n(Any sedation)"]
    )
    ax2.set_ylabel("Pooled ROC AUC")
    ax2.set_ylim(0.72, 0.94)
    ax2.set_title("(b) Discrimination across MOAA/S thresholds", fontweight="bold", pad=8)
    ax2.grid(axis="y", color="#ECECEC", linewidth=0.7)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "dosei_fig_moaas_decomp.png")
    plt.close(fig)


def make_ce_sensitivity() -> None:
    sch = pd.read_csv(RESULTS_DIR / "ce_loc_schnider.csv")
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    asa_styles = {
        1: (TEAL, "o", "ASA I (n = 15)"),
        2: (BLUE, "s", "ASA II (n = 79)"),
        3: (ORANGE, "^", "ASA III (n = 45)"),
    }
    for asa_val, (col, mk, lbl) in asa_styles.items():
        sub = sch[sch["asa"] == asa_val]
        ax.scatter(
            sub["age"],
            sub["ce_loc"],
            color=col,
            marker=mk,
            s=28,
            alpha=0.82,
            label=lbl,
            edgecolors="white",
            linewidths=0.4,
        )
    m, b = np.polyfit(sch["age"], sch["ce_loc"], 1)
    xs = np.linspace(sch["age"].min(), sch["age"].max(), 100)
    ax.plot(
        xs, m * xs + b, color="#333333", linestyle="--", linewidth=1.2, label="Linear trend ($\\rho = -0.34$)"
    )
    ax.set_xlabel("Patient age (years)")
    ax.set_ylabel("Schnider $C_e$ at first LOC ($\\mu$g/mL)")
    ax.set_ylim(0.8, 10.6)
    ax.set_title("Inter-patient $C_e$ at first LOC (n = 139)", fontweight="bold", pad=8)
    ax.grid(color="#ECECEC", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_GRAY,
        fontsize=7.2,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dosei_fig_ce_sensitivity.png")
    plt.close(fig)


def make_titration_and_nextsoc() -> None:
    tit = pd.read_csv(RESULTS_DIR / "check_titration.csv")
    ns = pd.read_csv(RESULTS_DIR / "check_nextsoc.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    settings = [
        ("loc: PK (main)", "LOC: main PK"),
        ("loc: PK + dose history", "LOC: PK + dose hist."),
        ("loc: first LOC of each sedation, PK", "LOC: first LOC only"),
        ("roc: PK (main)", "ROC: main PK"),
        ("roc: PK + dose history", "ROC: PK + dose hist."),
        ("roc: no bolus in the last 2 min, PK", "ROC: no bolus (2 min)"),
    ]
    ys = np.arange(len(settings))[::-1]
    ax1.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
    ax1.axhline(2.5, color="#999999", linestyle=":", linewidth=0.9, zorder=1)
    for y_pos, (key, _lbl) in zip(ys, settings, strict=True):
        for fam, col, mk, dy, name in [
            ("pEEG abs", BLUE, "o", +0.14, "+ pEEG abs"),
            ("CNN", ORANGE, "D", -0.14, "+ CNN"),
        ]:
            sub = tit[(tit["setting"] == key) & (tit["added"] == fam)]
            r = sub.iloc[0]
            g, lo, hi = float(r.gain), float(r.lo), float(r.hi)
            ax1.errorbar(
                g,
                y_pos + dy,
                xerr=[[g - lo], [hi - g]],
                fmt=mk,
                color=col,
                markersize=4.8,
                elinewidth=1.2,
                capsize=2.2,
                zorder=3,
                label=name if key == "loc: PK (main)" else None,
            )
    ax1.set_yticks(ys)
    ax1.set_yticklabels([s[1] for s in settings])
    ax1.set_xlabel("Incremental AUC gain over baseline (95% CI)")
    ax1.set_xlim(-0.075, 0.105)
    ax1.set_title("(a) Clinician-titration sensitivity", fontweight="bold", pad=8)
    ax1.grid(axis="x", color="#ECECEC", linewidth=0.7)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY)

    keep = [
        ("dummy (stratified)", "Dummy\n(stratified)"),
        ("pEEG + demographics (RF, Garbe-like)", "pEEG + demo\n(Garbe-like RF)"),
        ("persistence (current SoC)", "Persistence\n(no change)"),
        ("persistence + PK (logistic)", "Persistence\n+ PK"),
        ("persistence + PK + depth + pEEG (logistic)", "Persistence\n+ PK + EEG"),
    ]
    sub_ns = ns.set_index("model").loc[[k[0] for k in keep]]
    x = np.arange(len(keep))
    w = 0.36
    acc = sub_ns["accuracy"].to_numpy()
    cauc = sub_ns["change_auc"].to_numpy()
    b1 = ax2.bar(x - w / 2, acc, width=w, color=BLUE, label="Next-SOC accuracy")
    b2 = ax2.bar(x + w / 2, cauc, width=w, color=TEAL, label="State-change AUC")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#333333",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels([k[1] for k in keep], fontsize=7.8)
    ax2.set_ylim(0.40, 1.00)
    ax2.set_ylabel("Score")
    ax2.set_title("(b) Next-SOC (+30 s) persistence benchmark", fontweight="bold", pad=8)
    ax2.grid(axis="y", color="#ECECEC", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dosei_fig_titration_nextsoc.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_main_benchmark()
    make_moaas_decomp()
    make_ce_sensitivity()
    make_titration_and_nextsoc()
    print("Wrote figures to", FIG_DIR)


if __name__ == "__main__":
    main()
