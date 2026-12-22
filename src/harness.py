"""Experiment harness: tuning by leave-one-zone-out, 5 seeds, test-zone evaluation,
location-level bootstrap, paired comparisons for H2/H3, the H1 data analysis, and tables.

  python -m src.harness --data data/synth --configs C0 C1 C2 C3 A1 A2 A3 A4 --out results/synth

Protocol (pre-registered):
  1. Hyper-parameters (lambda) are chosen by LOZO over the development zones only: train on
     4 dev zones, score the EMD on the 5th, average over the 5 folds, seed 0.
  2. With the chosen value, train on all dev zones with 5 seeds; predict the test zone.
     Predictions are averaged over seeds; the seed-to-seed SD is reported beside each metric.
  3. 95% intervals come from 2000 bootstrap resamples of test-zone LOCATIONS (a location's
     day and night photos move together). Model differences (C3 - C2, C3 - A2, ...) are
     computed on the same resamples, so their intervals are paired.
  4. The noise ceiling from the ratings pipeline is printed beside the Spearman scores.
  The test zone is touched once, after every choice is fixed. LOZO results over the dev
  zones are also reported as a second, larger (but tuned-on) view.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.io_paths import find
from scipy.stats import pearsonr, spearmanr

from src import splits as S
from src.models import GROUPS, Data, make

SEEDS = [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- data


def load_data(d: Path, emb_key: str, drop_zones=()) -> Data:
    man = pd.read_csv(find(d, "manifest.csv", "manifest_public.csv"))
    # drop_zones is applied before anything else is read, so rows of a dropped zone never
    # reach the Data object: in dev-only mode the sealed test zone is not loaded at all.
    if len(drop_zones):
        man = man[~man.zone.isin(set(drop_zones))].reset_index(drop=True)
    t = pd.read_csv(d / "targets.csv").set_index("image_id")
    _emb = {"clip": "emb_clip_b32.npz", "dino": "emb_dinov2.npz"}[emb_key]
    z = np.load(find(d, _emb, f"embeddings/{_emb}"), allow_pickle=True)
    pos = {k: i for i, k in enumerate(z["ids"])}
    missing = set(man.image_id) - set(pos)
    if missing:
        raise SystemExit(f"{len(missing)} manifest images have no embedding")
    man = man[man.image_id.isin(t.index)]
    t = t.loc[man.image_id]
    X = z["X"][[pos[i] for i in man.image_id]]
    P = {g: t[[f"p{k}_{g}" for k in range(1, 6)]].values for g in GROUPS + ["all"]}
    return Data(man.image_id.values, X, man.brightness_mean.values, (man.time_of_day == "night").values.astype(int),
                P, {g: t[f"valid_{g}"].values.astype(bool) for g in GROUPS + ["all"]},
                {g: t[f"mean_{g}"].values for g in GROUPS + ["all"]}, man.location_id.values, man.zone.values)


# ---------------------------------------------------------------- metrics
def _emd1(p, q):
    return np.abs(np.cumsum(p, 1) - np.cumsum(q, 1)).sum(1)


def metrics(pred, d: Data, idx=None) -> dict:
    idx = np.arange(len(d.ids)) if idx is None else idx
    out = {}
    for g in GROUPS:
        v = idx[d.valid[g][idx]]
        pm, om = pred.mean[g][v], d.mean[g][v]
        out[f"spearman_{g}"] = spearmanr(pm, om)[0] if len(v) > 2 and np.std(pm) > 0 else np.nan
        out[f"mae_{g}"] = float(np.abs(pm - om).mean())
        if g in pred.dist:
            pd_, od = pred.dist[g][v], d.P[g][v]
            out[f"emd_{g}"] = float(_emd1(pd_, od).mean())
            psd = np.sqrt((pd_ * (np.arange(1, 6) - pm[:, None]) ** 2).sum(1))
            osd = np.sqrt((od * (np.arange(1, 6) - om[:, None]) ** 2).sum(1))
            out[f"spread_r_{g}"] = pearsonr(psd, osd)[0] if np.std(psd) > 1e-9 else np.nan
    both = idx[d.valid["women"][idx] & d.valid["men"][idx]]
    pg = pred.mean["men"][both] - pred.mean["women"][both]
    og = d.mean["men"][both] - d.mean["women"][both]
    out["gap_mae"] = float(np.abs(pg - og).mean())
    out["gap_spearman"] = spearmanr(pg, og)[0] if np.std(pg) > 1e-9 else np.nan
    out["gap_bias"] = float((pg - og).mean())
    return out


def location_bootstrap(preds: dict, d: Data, n=2000, seed=0) -> dict:
    """preds: config -> Pred on d. Returns per-config metric CIs and paired differences."""
    rng = np.random.default_rng(seed)
    locs = np.unique(d.loc)
    by_loc = {l: np.where(d.loc == l)[0] for l in locs}
    samples = {c: [] for c in preds}
    for _ in range(n):
        idx = np.concatenate([by_loc[l] for l in rng.choice(locs, len(locs))])
        for c, p in preds.items():
            samples[c].append(metrics(p, d, idx))
    return {c: pd.DataFrame(s) for c, s in samples.items()}


def ci(series):
    s = np.asarray(series, float); s = s[~np.isnan(s)]
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))] if len(s) else [np.nan, np.nan]


# ---------------------------------------------------------------- training
def avg_preds(ps):
    from src.models import Pred
    mean = {g: np.mean([p.mean[g] for p in ps], 0) for g in GROUPS}
    dist = {g: np.mean([p.dist[g] for p in ps], 0) for g in GROUPS} if ps[0].dist else {}
    return Pred(mean, dist)


def tune(config, data, d_split, log):
    factory, _, grid = make(config)
    if not grid:
        return {}
    (k, values), = grid.items()
    man = pd.DataFrame({"image_id": data.ids, "zone": data.zone})
    pos = {i: n for n, i in enumerate(data.ids)}
    scores = {}
    for v in values:
        fold_scores = []
        for z, tr, va in S.lozo_folds(man.assign(location_id=data.loc), d_split):
            tri, vai = [pos[i] for i in tr], [pos[i] for i in va]
            m = factory().fit(data.subset(tri), seed=0, **{k: v})
            p = m.predict(data.subset(vai))
            mt = metrics(p, data.subset(vai))
            fold_scores.append(np.mean([mt[f"emd_{g}"] for g in GROUPS]))
        scores[v] = float(np.mean(fold_scores))
    best = min(scores, key=scores.get)
    log[config] = {"param": k, "lozo_emd": scores, "chosen": best}
    return {k: best}


def oof_predict(config, data, d_split, hp, seeds, ckpt_dir=None):
    """Out-of-fold predictions over the development zones (interim, dev-only mode).

    Every development image is predicted by a model that never saw its zone during
    training, so the pooled predictions are honest held-out predictions. They are still
    optimistic in one respect: lambda was tuned by LOZO over these same zones, so the
    dev numbers are tuned-on. The sealed test zone remains the only untouched estimate.

    Returns (pooled seed-averaged Pred over all rows of `data`, per-fold table,
    per-seed pooled metrics for the seed-to-seed SD).
    """
    from src.models import Pred
    factory, *_ = make(config)
    use_seeds = list(seeds) if (factory().kind != "mean" or config == "C2") else [0]
    if config == "A5":
        use_seeds = use_seeds[:3]                  # Amendment 5: fine-tuning uses 3 seeds
    man = pd.DataFrame({"image_id": data.ids, "zone": data.zone, "location_id": data.loc})
    pos = {i: n for n, i in enumerate(data.ids)}
    N = len(data.ids)
    acc = {s: ({g: np.full(N, np.nan) for g in GROUPS}, {g: np.full((N, 5), np.nan) for g in GROUPS})
           for s in use_seeds}
    has_dist, fold_rows = False, []
    for z, tr, va in S.lozo_folds(man, d_split):
        tri, vai = [pos[i] for i in tr], [pos[i] for i in va]
        sub_tr, sub_va = data.subset(tri), data.subset(vai)
        ps = []
        for s in use_seeds:
            fitted = factory().fit(sub_tr, seed=s, **hp)
            if ckpt_dir is not None and hasattr(fitted, "net"):
                # D-L: the proposed model's weights for every seed and every development
                # fold, so a reader can load the exact model behind any reported number.
                import torch as _torch
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                _torch.save({"state_dict": fitted.net.state_dict(), "config": config,
                             "held_out_zone": z, "seed": s, "hyperparams": hp},
                            ckpt_dir / f"{config}_heldout-{z}_seed{s}.pt")
            p = fitted.predict(sub_va)
            ps.append(p)
            for g in GROUPS:
                acc[s][0][g][vai] = p.mean[g]
                if p.dist:
                    acc[s][1][g][vai] = p.dist[g]
            has_dist = has_dist or bool(p.dist)
        fold_rows.append({"held_out": z, "n_images": len(vai), **metrics(avg_preds(ps), sub_va)})
    seed_preds = [Pred(acc[s][0], acc[s][1] if has_dist else {}) for s in use_seeds]
    pooled = avg_preds(seed_preds)
    seed_metrics = pd.DataFrame([metrics(sp, data) for sp in seed_preds])
    return pooled, pd.DataFrame(fold_rows), seed_metrics


def lozo_eval(config, data, d_split, hp):
    """Second view: LOZO predictions for every dev zone (seed 0), pooled."""
    factory, *_ = make(config)
    man = pd.DataFrame({"image_id": data.ids, "zone": data.zone, "location_id": data.loc})
    pos = {i: n for n, i in enumerate(data.ids)}
    rows = []
    for z, tr, va in S.lozo_folds(man, d_split):
        m = factory().fit(data.subset([pos[i] for i in tr]), seed=0, **hp)
        rows.append({"held_out": z, **metrics(m.predict(data.subset([pos[i] for i in va])), data.subset([pos[i] for i in va]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- H1 (data only)
def h1_analysis(d: Data, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    both = d.valid["women"] & d.valid["men"]
    gap = d.mean["men"] - d.mean["women"]
    locs = np.unique(d.loc[both])
    by_loc = {l: np.where((d.loc == l) & both)[0] for l in locs}

    def stats(idx):
        g, nt = gap[idx], d.night[idx]
        return {"gap_all": g.mean(), "gap_day": g[nt == 0].mean(), "gap_night": g[nt == 1].mean(),
                "night_minus_day": g[nt == 1].mean() - g[nt == 0].mean()}
    point = stats(np.where(both)[0])
    boots = pd.DataFrame([stats(np.concatenate([by_loc[l] for l in rng.choice(locs, len(locs))])) for _ in range(n)])
    return {k: {"estimate": float(v), "ci95": ci(boots[k])} for k, v in point.items()} | {"n_images": int(both.sum())}


# ---------------------------------------------------------------- main
def run(data_dir: Path, configs, out: Path, n_boot=2000, seeds=SEEDS, do_lozo=True, dev_only=False):
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(find(data_dir, "manifest.csv", "manifest_public.csv"))
    d_split = S.load(man, data_dir / "splits.json")
    leak = S.leakage_checks(man, d_split)
    assert all(ok for ok, _ in leak.values()), f"leakage check failed: {leak}"
    drop = (d_split["test_zone"],) if dev_only else ()
    datasets = {k: load_data(data_dir, k, drop_zones=drop) for k in {make(c)[1] for c in configs}}
    if dev_only:
        for k, v in datasets.items():
            assert d_split["test_zone"] not in set(np.unique(v.zone)), \
                f"test zone {d_split['test_zone']} reached the {k} data in dev-only mode"
    from src import models as M
    if "A6" in configs:
        z = np.load(find(data_dir, "emb_clip_b32_aug.npz", "embeddings/emb_clip_b32_aug.npz"))
        assert not (set(z["ids"]) & set(man.image_id[man.zone == d_split["test_zone"]])), \
            "augmented copies exist for test-zone images"
        M.AUX["aug"] = (z["ids"], z["X"])
    if "A5" in configs:
        z = np.load(find(data_dir, "clip_b32_tokens_pre_last.npz", "embeddings/clip_b32_tokens_pre_last.npz"))
        M.AUX["tokens"] = (z["ids"], z["T"])
    test_mask = {k: v.zone == d_split["test_zone"] for k, v in datasets.items()}
    report = {"mode": "dev_only" if dev_only else "test", "test_zone": d_split["test_zone"],
              "test_zone_evaluated": not dev_only, "manifest_hash": d_split["manifest_hash"],
              "dev_zones": d_split["dev_zones"], "tuning": {}, "seeds": seeds, "n_boot": n_boot}
    preds, seed_metrics, lozo_tables = {}, {}, {}
    for c in configs:
        factory, ek, _ = make(c)
        data = datasets[ek]
        if dev_only:
            hp = tune(c, data, d_split, report["tuning"])
            ck = (out / "checkpoints") if c == "C3" else None
            preds[c], lozo_tables[c], seed_metrics[c] = oof_predict(c, data, d_split, hp, seeds, ck)
        else:
            dev = data.subset(np.where(~test_mask[ek])[0])
            hp = tune(c, dev, d_split, report["tuning"])
            te = data.subset(np.where(test_mask[ek])[0])
            run_seeds = (seeds if factory().kind != "mean" or c == "C2" else [0])
            run_seeds = run_seeds[:3] if c == "A5" else run_seeds
            ps = [factory().fit(dev, seed=s, **hp).predict(te) for s in run_seeds]
            seed_metrics[c] = pd.DataFrame([metrics(p, te) for p in ps])
            preds[c] = avg_preds(ps)
            if do_lozo:
                lozo_tables[c] = lozo_eval(c, dev, d_split, hp)
        print(f"  {c} done ({time.time() - t0:.0f}s)", flush=True)
    ref_key = "clip" if "clip" in datasets else next(iter(datasets))
    te_ref = datasets[ref_key] if dev_only else datasets[ref_key].subset(np.where(test_mask[ref_key])[0])
    boots = location_bootstrap(preds, te_ref, n_boot)

    rows = []
    for c in configs:
        point = metrics(preds[c], te_ref)
        for k, v in point.items():
            rows.append({"config": c, "metric": k, "value": v, "ci_lo": ci(boots[c][k])[0], "ci_hi": ci(boots[c][k])[1],
                         "seed_sd": float(seed_metrics[c][k].std()) if len(seed_metrics[c]) > 1 else 0.0})
    table = pd.DataFrame(rows)
    comparisons = {}
    for a, b, why in [("C3", "C2", "H2 group-aware vs single score"), ("C3", "A1", "H2 group conditioning (same loss)"),
                      ("C3", "A2", "H3 sqEMD vs cross-entropy"), ("C3", "A3", "partial pooling vs independent heads"),
                      ("C3", "A4", "CLIP vs DINOv2"), ("C3", "A5", "frozen vs fine-tuned last block"),
                      ("C3", "A6", "no augmentation vs augmentation"), ("F1", "C3", "F1 fix vs C3 (adoption rule)"),
                      ("F1", "C0", "F1 vs day/night mean"),
                      ("C3", "C0", "vs day/night mean"), ("C3", "C1", "vs brightness")]:
        if a in boots and b in boots:
            res = {}
            for k in boots[a].columns:
                if k in boots[b].columns:
                    diff = boots[a][k] - boots[b][k]
                    res[k] = {"diff": float(metrics(preds[a], te_ref)[k] - metrics(preds[b], te_ref)[k]), "ci95": ci(diff)}
            comparisons[f"{a}-{b}"] = {"question": why, **res}
    report["comparisons"] = comparisons
    report["h1"] = h1_analysis(datasets[ref_key])
    rr = data_dir / "ratings_report.json"
    if dev_only:
        # The pooled ceiling in ratings_report.json spans every zone. Recompute it over the
        # development images alone, so no number printed beside a model score is informed
        # by the sealed test zone.
        from src import ratings as RT
        kept = pd.read_csv(find(data_dir, "ratings_clean.csv", "ratings_long.csv"))
        if "rater_id" not in kept.columns:
            kept = kept.rename(columns={"rater": "rater_id"})
        dev_ids = set(datasets[ref_key].ids)
        report["noise_ceiling"] = RT.noise_ceiling(kept[kept.image_id.isin(dev_ids)], reps=200)
        report["noise_ceiling_scope"] = "development zones only"
    else:
        report["noise_ceiling"] = json.loads(rr.read_text(encoding="utf-8"))["noise_ceiling"] if rr.exists() else None
        report["noise_ceiling_scope"] = "all zones"
    report["runtime_s"] = round(time.time() - t0, 1)

    table.to_csv(out / ("dev_metrics.csv" if dev_only else "test_metrics.csv"), index=False, lineterminator="\n")
    if lozo_tables:
        pd.concat([t.assign(config=c) for c, t in lozo_tables.items()]).to_csv(out / "lozo_metrics.csv", index=False, lineterminator="\n")
    pred_rows = []
    for c, p in preds.items():
        for g in GROUPS:
            df = pd.DataFrame({"config": c, "image_id": te_ref.ids, "group": g, "pred_mean": p.mean[g]})
            if p.dist:
                for k in range(5):
                    df[f"pred_p{k + 1}"] = p.dist[g][:, k]
            pred_rows.append(df)
    pf = out / ("dev_oof_predictions.csv" if dev_only else "test_predictions.csv")
    pd.concat(pred_rows).to_csv(pf, index=False, lineterminator="\n")
    report["predictions_sha256"] = hashlib.sha256(pf.read_bytes()).hexdigest()
    (out / "report.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(report, indent=1, default=float))
    (out / "results.md").write_text(encoding="utf-8", newline="\n", data=render_md(table, report, lozo_tables))
    return table, report


def render_md(table, report, lozo):
    def cell(c, m):
        r = table[(table.config == c) & (table.metric == m)]
        if r.empty or np.isnan(r.value.iloc[0]):
            return "-"
        r = r.iloc[0]
        return f"{r.value:.3f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
    cfgs = list(dict.fromkeys(table.config))
    mets = ["spearman_women", "spearman_men", "mae_women", "mae_men", "gap_mae", "gap_spearman", "emd_women", "emd_men",
            "spread_r_women", "spread_r_men"]
    dev_only = report.get("mode") == "dev_only"
    if dev_only:
        L = ["# Development-zone results (test zone sealed)", "",
             f"Zones {', '.join(report['dev_zones'])}. Test zone {report['test_zone']} is sealed: none of "
             f"its ratings were loaded, scored or plotted for this run. Manifest {report['manifest_hash']}.", "",
             "Every figure is a pooled **out-of-fold** leave-one-zone-out prediction: each image is "
             "predicted by a model that never trained on its zone. These numbers are still tuned-on "
             "(lambda was chosen by LOZO over these same zones), so they are optimistic relative to "
             "the sealed test zone, which is evaluated once, for the final submission.", "",
             "Point estimate on seed-averaged predictions, [95% location bootstrap].", ""]
    else:
        L = [f"# Results (test zone {report['test_zone']}, manifest {report['manifest_hash']})", "",
             "Point estimate on seed-averaged predictions, [95% location bootstrap].", ""]
    L += ["| metric | " + " | ".join(cfgs) + " |", "|---|" + "---|" * len(cfgs)]
    L += [f"| {m} | " + " | ".join(cell(c, m) for c in cfgs) + " |" for m in mets]
    nc = report.get("noise_ceiling") or {}
    if nc:
        L += ["", "Noise ceiling for Spearman, sqrt of split-half reliability (Spearman-Brown): " +
              ", ".join(f"{g} {v['spearman_ceiling']:.3f} (reliability {v.get('reliability', float('nan')):.3f})" for g, v in nc.items() if v)]
    L += ["", "## Paired comparisons (A minus B, 95% CI)", "", "| comparison | question | spearman_women | spearman_men | gap_mae | emd_women | emd_men |",
          "|---|---|---|---|---|---|---|"]
    for k, v in report["comparisons"].items():
        f = lambda m: f"{v[m]['diff']:+.3f} [{v[m]['ci95'][0]:+.2f}, {v[m]['ci95'][1]:+.2f}]" if m in v and not np.isnan(v[m]['diff']) else "-"
        L.append(f"| {k} | {v['question']} | {f('spearman_women')} | {f('spearman_men')} | {f('gap_mae')} | {f('emd_women')} | {f('emd_men')} |")
    h = report["h1"]
    scope = "development zones only" if dev_only else "all zones"
    L += ["", f"## H1 (observed ratings, {scope})", "", f"n images with both groups valid: {h['n_images']}", ""]
    L += [f"- {k}: {v['estimate']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in h.items() if isinstance(v, dict)]
    L += ["", "## Hyper-parameters chosen by LOZO on dev zones", ""]
    L += [f"- {c}: {v['param']} = {v['chosen']} (LOZO EMD by value: " + ", ".join(f"{k}: {s:.3f}" for k, s in v['lozo_emd'].items()) + ")"
          for c, v in report["tuning"].items()]
    if lozo:
        head = ("## Per-fold results (seed-averaged, each zone held out in turn)" if dev_only
                else "## LOZO over dev zones (seed 0, mean over held-out zones)")
        L += ["", head, "", "| config | spearman_women | spearman_men | gap_mae | emd_women |", "|---|---|---|---|---|"]
        for c, t in lozo.items():
            g = lambda m: f"{t[m].mean():.3f}" if m in t else "-"
            L.append(f"| {c} | {g('spearman_women')} | {g('spearman_men')} | {g('gap_mae')} | {g('emd_women')} |")
        if dev_only:
            L += ["", "Fold by fold. Z2 (28 locations) and Z3 (24) are small, so their columns are noisy "
                      "and should not be read as evidence on their own.", "",
                  "| config | zone | n images | spearman_women | spearman_men | gap_mae |", "|---|---|---|---|---|---|"]
            for c, t in lozo.items():
                for _, row in t.iterrows():
                    f = lambda m: f"{row[m]:.3f}" if m in row and not pd.isna(row[m]) else "-"
                    L.append(f"| {c} | {row['held_out']} | {int(row['n_images'])} | "
                             f"{f('spearman_women')} | {f('spearman_men')} | {f('gap_mae')} |")
    L += ["", f"Predictions file sha256: `{report['predictions_sha256']}`", f"Runtime: {report['runtime_s']} s"]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--configs", nargs="+", default=["C0", "C1", "C2", "C3", "A1", "A2", "A3", "A4"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-lozo", action="store_true")
    ap.add_argument("--dev-only", action="store_true",
                    help="interim mode: never load, score or plot the sealed test zone; "
                         "report pooled out-of-fold LOZO predictions over the development zones")
    a = ap.parse_args(argv)
    run(Path(a.data), a.configs, Path(a.out), a.boot, do_lozo=not a.no_lozo, dev_only=a.dev_only)
    print((Path(a.out) / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
