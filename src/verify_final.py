"""Independent re-computation of the final headline numbers (Part II).

Like src/verify.py, nothing here imports the functions it checks: every quantity is recomputed
from the released CSVs and result files with plain numpy/pandas and compared with what the
harness wrote. Any disagreement is a FAIL and the script exits non-zero.

  python -m src.verify_final --data data --out results/final_test/verification_final.md
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = []


def say(ok, label, detail):
    OUT.append(f"| {'PASS' if ok else 'FAIL'} | {label} | {detail} |")
    print(f"{'PASS' if ok else 'FAIL'}  {label}: {detail}")
    return bool(ok)


def emd(P, Q):
    return np.abs(np.cumsum(P, 1) - np.cumsum(Q, 1)).sum(1)


def table(path):
    t = pd.read_csv(path)
    return {(r.config, r.metric): r.value for r in t.itertuples()}


def recompute(pred, t, ids, config, g):
    p = pred[(pred.config == config) & (pred.group == g)].set_index("image_id").loc[ids]
    tt = t.set_index("image_id").loc[ids]
    v = tt[f"valid_{g}"].values.astype(bool)
    Q = tt[[f"p{k}_{g}" for k in range(1, 6)]].values[v]
    out = {"spearman": spearmanr(p.pred_mean.values[v], tt[f"mean_{g}"].values[v])[0],
           "mae": np.abs(p.pred_mean.values[v] - tt[f"mean_{g}"].values[v]).mean()}
    if p.pred_p1.notna().all():
        out["emd"] = emd(p[[f"pred_p{k}" for k in range(1, 6)]].values[v], Q).mean()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dev", default="results/final_dev")
    ap.add_argument("--test", default="results/final_test")
    ap.add_argument("--model", default="results/final_model")
    ap.add_argument("--out", default="results/final_test/verification_final.md")
    a = ap.parse_args(argv)
    d, dev, test, mdl = Path(a.data), Path(a.dev), Path(a.test), Path(a.model)
    man = pd.read_csv(d / "manifest_public.csv")
    t = pd.read_csv(d / "targets.csv")
    tz = json.loads((d / "splits.json").read_text(encoding="utf-8"))["test_zone"]
    z4 = set(man.image_id[man.zone == tz])
    ok = True

    # structure
    dp = pd.read_csv(dev / "dev_oof_predictions.csv")
    tp = pd.read_csv(test / "test_predictions.csv")
    ok &= say(not (set(dp.image_id) & z4), "no test-zone image in development predictions", f"{len(set(dp.image_id))} ids")
    ok &= say(set(tp.image_id) == z4, "test predictions cover exactly the test zone", f"{len(set(tp.image_id))} of {len(z4)}")
    ok &= say(json.loads((dev / "report.json").read_text(encoding="utf-8"))["mode"] == "dev_only", "development run marked dev-only", "")
    fz = json.loads((mdl / "frozen.json").read_text(encoding="utf-8"))
    ok &= say(hashlib.sha256((mdl / "bundle.pt").read_bytes()).hexdigest() == fz["bundle_sha256"], "frozen bundle hash matches frozen.json", fz["bundle_sha256"][:12])
    ok &= say(hashlib.sha256((dev / "dev_oof_predictions.csv").read_bytes()).hexdigest() == fz["dev_predictions_sha256"],
              "development predictions unchanged since the freeze", fz["dev_predictions_sha256"][:12])
    ok &= say(hashlib.sha256((d / "splits.json").read_bytes()).hexdigest() == fz["splits_sha256"], "split file unchanged", fz["splits_sha256"][:12])

    # metrics on Z4 and development
    for name, res, pred, ids in (("Z4", test, tp, sorted(z4)), ("dev", dev, dp, sorted(set(dp.image_id)))):
        tab = table(res / ("test_metrics.csv" if name == "Z4" else "dev_metrics.csv"))
        for c in ("C0", "C3", "A5", "A6", "F1"):
            for g in ("women", "men"):
                r = recompute(pred, t, ids, c, g)
                for k, v in r.items():
                    ref = tab[(c, f"{k}_{g}")]
                    ok &= say(abs(v - ref) < 1e-6, f"{name} {c} {k} {g}", f"{v:.4f} vs {ref:.4f}")

    # H1 on Z4 from the raw ratings, a different path from targets.csv
    r = pd.read_csv(d / "ratings_long.csv")
    r = r[r.image_id.isin(z4)]
    m = r.groupby(["image_id", "gender"]).rating.agg(["mean", "size"]).unstack()
    keep = (m["size"]["woman"] >= 10) & (m["size"]["man"] >= 10)
    gap = (m["mean"]["man"] - m["mean"]["woman"])[keep]
    tod = man.set_index("image_id").time_of_day.loc[gap.index]
    h1 = json.loads((test / "h1_Z4.json").read_text(encoding="utf-8"))
    ok &= say(abs(gap.mean() - h1["gap_all"]["estimate"]) < 1e-6, "Z4 H1 overall gap from raw ratings", f"{gap.mean():+.4f}")
    nd = gap[tod == "night"].mean() - gap[tod == "day"].mean()
    ok &= say(abs(nd - h1["night_minus_day"]["estimate"]) < 1e-6, "Z4 H1 night minus day from raw ratings", f"{nd:+.4f}")

    Path(a.out).write_text(encoding="utf-8", newline="\n", data="# Final verification\n\nRecomputed from released files without the code that produced them.\n\n"
                           "| result | check | detail |\n|---|---|---|\n" + "\n".join(OUT) + "\n\n"
                           + ("ALL CHECKS PASSED\n" if ok else "SOME CHECKS FAILED\n"))
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
