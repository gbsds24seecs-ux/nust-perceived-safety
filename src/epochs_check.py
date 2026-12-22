"""Exploratory check of training length (development zones only; written after the freeze).

  python -m src.epochs_check --data data --out results/final_dev/epochs_check

Every trained configuration uses 300 full-batch epochs with no early stopping (models._Torch).
This script asks whether that is too long, for C3 and the fix F1, at lambda = 0.01 (C3's
chosen value). It is exploratory: it was not in Amendment 5, it never loads the test zone,
and it changes neither the frozen model nor any reported test-zone number.

Part 1 (fixed lengths): inside every LOZO fold the model is trained once for 300 epochs and
the held-out zone is predicted after each epoch in EPOCHS, 5 seeds averaged.
Part 2 (honest choice): for each held-out zone the epoch count is chosen from the other four
zones only (an inner leave-one-zone-out over those four, pooled EMD), then the model is
retrained on all four zones for that many epochs and the held-out zone is predicted.
Paired location-bootstrap intervals compare the chosen-length predictions with the
300-epoch predictions and with C0.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import splits as S
from src.harness import load_data, metrics, avg_preds, location_bootstrap, ci
from src.models import GROUPS, Pred, make

EPOCHS = [5, 10, 20, 30, 50, 100, 150, 200, 300]


def _predict(m, d):
    if hasattr(m, "_anchor"):                    # F1: anchor on the day/night table of d
        m.net.anchor = m._anchor(d.night)
    return m.forward_pred(m._prep(d.X))


def train_track(config, dtr, dev, seed, lam, epochs):
    """Train for max(epochs) epochs, returning {epoch: Pred on dev}. Same loop as _Torch.fit."""
    factory, *_ = make(config)
    m = factory()
    m.lam = lam
    if config == "F1":                           # what F1Anchored.fit does before training
        m.tab = {}
        for g in GROUPS:
            for n in (0, 1):
                k = dtr.valid[g] & (dtr.night == n)
                m.tab[g, n] = np.nanmean(dtr.P[g][k], 0)
        m._train_anchor = m._anchor(dtr.night)
    torch.manual_seed(seed); np.random.seed(seed)
    X = m._prep(dtr.X, fit=True)
    m.build(X.shape[1])
    opt = torch.optim.AdamW(m.net.parameters(), lr=m.lr, weight_decay=m.wd)
    tgt = {g: torch.tensor(np.nan_to_num(dtr.P[g]), dtype=torch.float32) for g in GROUPS + ["all"] if g in dtr.P}
    msk = {g: torch.tensor(dtr.valid[g], dtype=torch.float32) for g in dtr.valid}
    mean = {g: torch.tensor(np.nan_to_num(dtr.mean[g]), dtype=torch.float32) for g in dtr.mean}
    out, want = {}, set(epochs)
    for e in range(1, max(epochs) + 1):
        m.net.train()
        opt.zero_grad()
        loss = m.loss(X, tgt, msk, mean)
        loss.backward(); opt.step()
        if e in want:
            m.net.eval()
            with torch.no_grad():
                out[e] = _predict(m, dev)
    return out


def emd(p, d):
    mt = metrics(p, d)
    return np.mean([mt[f"emd_{g}"] for g in GROUPS])


def run(data_dir: Path, out: Path, seeds, lam=0.01, n_boot=2000):
    man = pd.read_csv(data_dir / "manifest_public.csv")
    d_split = S.load(man, data_dir / "splits.json")
    d = load_data(data_dir, "clip", drop_zones=(d_split["test_zone"],))
    assert d_split["test_zone"] not in set(d.zone)
    zones = list(d_split["dev_zones"])
    n = len(d.ids)
    rows, choice, full = [], {}, {}
    for c in ("C3", "F1"):
        fixed = {e: [None] * len(seeds) for e in EPOCHS}
        chosen = [None] * len(seeds)
        for si, s in enumerate(seeds):
            acc = {e: {"mean": {g: np.zeros(n) for g in GROUPS}, "dist": {g: np.zeros((n, 5)) for g in GROUPS}}
                   for e in EPOCHS + ["chosen"]}
            for z in zones:
                tr = np.where(d.zone != z)[0]; va = np.where(d.zone == z)[0]
                # Part 1: one 300-epoch run, predictions at every checkpoint
                for e, p in train_track(c, d.subset(tr), d.subset(va), s, lam, EPOCHS).items():
                    for g in GROUPS:
                        acc[e]["mean"][g][va] = p.mean[g]; acc[e]["dist"][g][va] = p.dist[g]
                # Part 2: choose the length from the other four zones only
                inner = {e: {"mean": {g: np.full(n, np.nan) for g in GROUPS},
                             "dist": {g: np.full((n, 5), np.nan) for g in GROUPS}} for e in EPOCHS}
                for z2 in [x for x in zones if x != z]:
                    tr2 = np.where((d.zone != z) & (d.zone != z2))[0]; va2 = np.where(d.zone == z2)[0]
                    for e, p in train_track(c, d.subset(tr2), d.subset(va2), s, lam, EPOCHS).items():
                        for g in GROUPS:
                            inner[e]["mean"][g][va2] = p.mean[g]; inner[e]["dist"][g][va2] = p.dist[g]
                sc = {e: emd(Pred({g: inner[e]["mean"][g][tr] for g in GROUPS},
                                  {g: inner[e]["dist"][g][tr] for g in GROUPS}), d.subset(tr)) for e in EPOCHS}
                best = min(sc, key=sc.get)
                choice.setdefault(c, {}).setdefault(z, []).append(best)
                p = train_track(c, d.subset(tr), d.subset(va), s, lam, [best])[best]
                for g in GROUPS:
                    acc["chosen"]["mean"][g][va] = p.mean[g]; acc["chosen"]["dist"][g][va] = p.dist[g]
            for e in EPOCHS:
                fixed[e][si] = Pred(acc[e]["mean"], acc[e]["dist"])
            chosen[si] = Pred(acc["chosen"]["mean"], acc["chosen"]["dist"])
            print(c, "seed", s, "done", flush=True)
        for e in EPOCHS:
            mt = metrics(avg_preds(fixed[e]), d)
            rows.append({"config": c, "epochs": e, **{k: mt[k] for k in
                         ("emd_women", "emd_men", "spearman_women", "spearman_men", "gap_mae")}})
        mt = metrics(avg_preds(chosen), d)
        rows.append({"config": c, "epochs": "chosen", **{k: mt[k] for k in
                     ("emd_women", "emd_men", "spearman_women", "spearman_men", "gap_mae")}})
        full[c, 300] = avg_preds(fixed[300]); full[c, "chosen"] = avg_preds(chosen)

    c0f, *_ = make("C0")
    c0 = {g: np.zeros(n) for g in GROUPS}; c0d = {g: np.zeros((n, 5)) for g in GROUPS}
    for z in zones:
        tr = np.where(d.zone != z)[0]; va = np.where(d.zone == z)[0]
        p = c0f().fit(d.subset(tr)).predict(d.subset(va))
        for g in GROUPS:
            c0[g][va] = p.mean[g]; c0d[g][va] = p.dist[g]
    full["C0", None] = Pred(c0, c0d)
    mt = metrics(full["C0", None], d)
    rows.append({"config": "C0", "epochs": "-", **{k: mt[k] for k in
                 ("emd_women", "emd_men", "spearman_women", "spearman_men", "gap_mae")}})

    keys = {"C3_300": ("C3", 300), "C3_chosen": ("C3", "chosen"), "F1_300": ("F1", 300),
            "F1_chosen": ("F1", "chosen"), "C0": ("C0", None)}
    bs = location_bootstrap({k: full[v] for k, v in keys.items()}, d, n=n_boot)
    pairs = [("F1_chosen", "F1_300"), ("F1_chosen", "C0"), ("C3_chosen", "C3_300"), ("C3_chosen", "C0"),
             ("F1_chosen", "C3_chosen")]
    comp = []
    for a, b in pairs:
        r = {"comparison": f"{a} - {b}"}
        for g in GROUPS:
            diff = bs[a][f"emd_{g}"] - bs[b][f"emd_{g}"]
            pt = metrics(full[keys[a]], d)[f"emd_{g}"] - metrics(full[keys[b]], d)[f"emd_{g}"]
            lo, hi = ci(diff)
            r.update({f"emd_{g}_diff": pt, f"emd_{g}_lo": lo, f"emd_{g}_hi": hi})
        comp.append(r)

    out.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows); cmp_ = pd.DataFrame(comp)
    tab.to_csv(out / "epochs_by_length.csv", index=False, lineterminator="\n", float_format="%.4f")
    cmp_.to_csv(out / "epochs_paired.csv", index=False, lineterminator="\n", float_format="%.4f")
    (out / "chosen_epochs.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(
        {c: {z: v for z, v in zz.items()} for c, zz in choice.items()}, indent=1))
    md = ["# Training length check (exploratory, development zones only)", "",
          f"lambda = {lam}, seeds {seeds}, LOZO over {', '.join(zones)}. Written after the freeze; "
          "the test zone is never loaded. See the module docstring of `src/epochs_check.py`.", "",
          "## EMD by training length (seed-averaged out-of-fold predictions)", "",
          "| config | epochs | EMD women | EMD men | Spearman women | Spearman men | gap MAE |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['config']} | {r['epochs']} | {r['emd_women']:.3f} | {r['emd_men']:.3f} | "
                  f"{r['spearman_women']:.3f} | {r['spearman_men']:.3f} | {r['gap_mae']:.3f} |")
    md += ["", "## Paired comparisons (2000 location-bootstrap resamples)", "",
           "| comparison | EMD women | EMD men |", "|---|---|---|"]
    for r in comp:
        md.append(f"| {r['comparison']} | {r['emd_women_diff']:+.3f} [{r['emd_women_lo']:+.3f}, {r['emd_women_hi']:+.3f}] | "
                  f"{r['emd_men_diff']:+.3f} [{r['emd_men_lo']:+.3f}, {r['emd_men_hi']:+.3f}] |")
    md += ["", "## Epoch counts chosen from the other four zones", ""]
    for c, zz in choice.items():
        md.append(f"- {c}: " + "; ".join(f"{z}: {v}" for z, v in zz.items()))
    (out / "epochs_check.md").write_text(encoding="utf-8", newline="\n", data="\n".join(md) + "\n")
    print("\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/final_dev/epochs_check"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    run(a.data, a.out, a.seeds, n_boot=a.n_boot)


if __name__ == "__main__":
    main()
