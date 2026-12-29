from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from torch import nn

from paths import BENCH_DIR, CACHE_DIR, FEATURES_DIR

FS = 100
WIN = 6000
STEP = 300
HOR = 60.0


def load() -> dict:
    data = {}
    for f in sorted(CACHE_DIR.glob("10-*_eeg.npz")):
        rid = f.stem.replace("_eeg", "")
        z = np.load(f)
        x = np.clip(z["x"] / 30.0, -10, 10).astype(np.float32)
        x[:, z["bad"]] = 0
        t0 = float(z["t0"])
        ev = pd.read_parquet(FEATURES_DIR / f"{rid}_events.parquet")
        soc = ev[ev.SOC.notna()].sort_values("t")
        ends = np.arange(WIN, x.shape[1] + 1, STEP)
        te = t0 + (ends - 1) / FS
        st = np.ones(len(te))
        for tt, v in zip(soc.t, soc.SOC, strict=True):
            st[te >= tt] = v
        lt, rt = soc[soc.SOC == 0].t.to_numpy(), soc[soc.SOC == 1].t.to_numpy()

        def within(marks: np.ndarray, te: np.ndarray = te) -> np.ndarray:
            j = np.searchsorted(marks, te, side="right")
            nxt = np.where(j < len(marks), marks[np.minimum(j, len(marks) - 1)], np.inf)
            return (nxt - te <= HOR).astype(np.float32)

        y = np.stack([(st == 0).astype(np.float32), within(lt), within(rt)], 1)
        m = np.stack([np.ones(len(te)), st == 1, st == 0], 1).astype(np.float32)
        badf = np.array([z["bad"][e - WIN : e].mean() for e in ends])
        data[rid] = {"x": x, "ends": ends, "te": te, "y": y, "m": m, "ok": badf <= 0.5}
    return data


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        def block(i: int, o: int, k: int, s: int, pool: int) -> nn.Sequential:
            layers = [nn.Conv1d(i, o, k, s, k // 2), nn.BatchNorm1d(o), nn.GELU()]
            if pool > 1:
                layers.append(nn.MaxPool1d(pool))
            return nn.Sequential(*layers)

        self.f = nn.Sequential(
            block(2, 32, 9, 2, 1),
            block(32, 32, 9, 2, 2),
            block(32, 64, 7, 1, 4),
            block(64, 64, 7, 1, 4),
            block(64, 96, 5, 1, 1),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(192, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.f(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


def batches(data: dict, rids: list[str], train: bool, bs: int, rng: np.random.Generator):
    idx = [
        (r, i)
        for r in rids
        for i in range(len(data[r]["ends"]))
        if (not train or data[r]["ok"][i])
    ]
    if train:
        rng.shuffle(idx)
    for b in range(0, len(idx), bs):
        chunk = idx[b : b + bs]
        X = np.stack(
            [data[r]["x"][:, data[r]["ends"][i] - WIN : data[r]["ends"][i]] for r, i in chunk]
        )
        Y = np.stack([data[r]["y"][i] for r, i in chunk])
        M = np.stack([data[r]["m"][i] for r, i in chunk])
        if train:
            X = X * rng.uniform(0.8, 1.25, (len(X), 1, 1)).astype(np.float32)
            sw = rng.random(len(X)) < 0.5
            X[sw] = X[sw][:, ::-1]
        yield (
            chunk,
            torch.from_numpy(np.ascontiguousarray(X)),
            torch.from_numpy(Y),
            torch.from_numpy(M),
        )


def pos_weight(data: dict, dev: torch.device) -> torch.Tensor:
    Yall = np.vstack([d["y"][d["ok"]] for d in data.values()])
    Mall = np.vstack([d["m"][d["ok"]] for d in data.values()])
    pos = (Yall * Mall).sum(0) / Mall.sum(0)
    print(f"# positive rate per head (soc, loc, roc): {np.round(pos, 3).tolist()}", flush=True)
    return torch.tensor((1 - pos) / pos, dtype=torch.float32, device=dev)


def fit_predict(
    data: dict,
    trr: list[str],
    ter: list[str],
    epochs: int,
    rng: np.random.Generator,
    dev: torch.device,
    pw: torch.Tensor,
    log: str = "",
) -> dict[str, np.ndarray]:
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    n_steps = epochs * (sum(int(data[r]["ok"].sum()) for r in trr) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=n_steps, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pw)
    for ep in range(epochs):
        net.train()
        tot, nb = 0.0, 0
        for _, X, Y, M in batches(data, trr, True, 256, rng):
            X, Y, M = X.to(dev), Y.to(dev), M.to(dev)
            loss = (lossf(net(X), Y) * M).sum() / M.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        print(f"  {log} epoch {ep}: train loss {tot / nb:.4f}", flush=True)
    net.eval()
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for r in ter:
            o = [
                net(X.to(dev)).float().cpu().numpy()
                for _, X, _, _ in batches(data, [r], False, 512, rng)
            ]
            out[r] = np.vstack(o)
    del net, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main() -> None:
    global WIN
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    WIN = int(float(sys.argv[3]) * FS) if len(sys.argv) > 3 else WIN
    name = sys.argv[4] if len(sys.argv) > 4 else "cnn_scores"
    print(f"# epochs {epochs}, seed {seed}, window {WIN / FS:.0f} s, output {name}", flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load()
    rids = sorted(data)
    n_ok = sum(int(d["ok"].sum()) for d in data.values())
    print(
        f"# {len(rids)} recordings, {sum(len(d['te']) for d in data.values())} windows "
        f"({n_ok} with <= 50 % artifact)",
        flush=True,
    )
    pw = pos_weight(data, dev)
    (BENCH_DIR / name).mkdir(parents=True, exist_ok=True)
    scores: dict[str, np.ndarray] = {}
    for k, (tr, te) in enumerate(GroupKFold(10).split(rids, groups=rids)):
        t_start = time.time()
        trr, ter = [rids[i] for i in tr], [rids[i] for i in te]
        scores.update(fit_predict(data, trr, ter, epochs, rng, dev, pw, log=f"fold {k}"))
        S = np.vstack([scores[r] for r in ter])
        Y = np.vstack([data[r]["y"] for r in ter])
        M = np.vstack([data[r]["m"] for r in ter])
        aucs = []
        for h in range(3):
            mk = M[:, h] > 0
            aucs.append(roc_auc_score(Y[mk, h], S[mk, h]) if len(set(Y[mk, h])) > 1 else np.nan)
        print(
            f"# fold {k}: {len(ter)} recordings, held-out window AUC soc {aucs[0]:.3f} "
            f"loc {aucs[1]:.3f} roc {aucs[2]:.3f} ({time.time() - t_start:.0f} s)",
            flush=True,
        )
    S = np.vstack([scores[r] for r in rids])
    Y = np.vstack([data[r]["y"] for r in rids])
    M = np.vstack([data[r]["m"] for r in rids])
    for h, head in enumerate(("soc", "loc", "roc")):
        mk = M[:, h] > 0
        print(f"# pooled held-out window AUC {head}: {roc_auc_score(Y[mk, h], S[mk, h]):.3f}")
    for r in rids:
        pd.DataFrame(
            {
                "t": data[r]["te"],
                "cnn_soc": scores[r][:, 0],
                "cnn_loc": scores[r][:, 1],
                "cnn_roc": scores[r][:, 2],
            }
        ).to_parquet(BENCH_DIR / name / f"{r}.parquet")


if __name__ == "__main__":
    main()
