"""Freeze the final model and build the prototype bundle (Amendment 5 items 10 and 11).

  python -m src.final_model --data data --dev results/final_dev --config C3 --out results/final_model

Trains the final configuration on ALL development zones with its LOZO-chosen hyper-parameter
and 5 seeds (the same fits the sealed test run uses), and saves:
  bundle.pt        fitted seed models, embedding standardisation, preprocessing note, versions
  unfamiliar.json  the unfamiliar-input threshold: 95th percentile, over LOZO folds, of the mean
                   cosine distance from each held-out development image to its 5 nearest
                   training embeddings (development data only)
  frozen.json      config, hyper-parameter, seeds, input hashes and the bundle hash, to be
                   saved to Drive before the test zone is opened
No test-zone row is read here.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import splits as S
from src.harness import load_data, SEEDS
from src.models import make

K_NN = 5


def knn_dist(Xq, Xr, k=K_NN):
    sims = Xq @ Xr.T
    part = np.sort(sims, 1)[:, -k:]
    return 1 - part.mean(1)


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--dev", default="results/final_dev")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results/final_model")
    a = ap.parse_args(argv)
    data_dir, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(data_dir / "manifest_public.csv")
    d_split = S.load(man, data_dir / "splits.json")
    tz = d_split["test_zone"]
    factory, ek, _ = make(a.config)
    d = load_data(data_dir, ek, drop_zones=(tz,))
    assert tz not in set(d.zone)
    tuning = json.loads((Path(a.dev) / "report.json").read_text(encoding="utf-8"))["tuning"]
    hp = {tuning[a.config]["param"]: tuning[a.config]["chosen"]} if a.config in tuning else {}

    # unfamiliar-input threshold from LOZO folds, development only
    Xn = d.X / np.linalg.norm(d.X, axis=1, keepdims=True)
    mf = pd.DataFrame({"image_id": d.ids, "zone": d.zone, "location_id": d.loc})
    pos = {i: n for n, i in enumerate(d.ids)}
    dists = []
    for z, tr, va in S.lozo_folds(mf, d_split):
        dists.append(knn_dist(Xn[[pos[i] for i in va]], Xn[[pos[i] for i in tr]]))
    dists = np.concatenate(dists)
    thr = float(np.percentile(dists, 95))
    (out / "unfamiliar.json").write_text(encoding="utf-8", newline="\n", data=json.dumps({"k": K_NN, "percentile": 95, "threshold": thr,
                                                     "median_heldout_distance": float(np.median(dists))}, indent=1))

    t0 = time.time()
    seeds = SEEDS[:3] if a.config == "A5" else SEEDS
    models = [factory().fit(d, seed=s, **hp) for s in seeds]
    bundle = {"config": a.config, "hyperparams": hp, "seeds": seeds, "models": models,
              "train_embeddings": Xn.astype(np.float32), "train_ids": d.ids,
              "embedding": ek, "preprocessing": "pad to square with mean RGB, resize 224 bicubic, CLIP ViT-B-32-quickgelu openai",
              "manifest_hash": d_split["manifest_hash"], "torch": torch.__version__}
    torch.save(bundle, out / "bundle.pt")
    frozen = {"frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": a.config, "hyperparams": hp,
              "seeds": seeds, "manifest_hash": d_split["manifest_hash"], "splits_sha256": sha(data_dir / "splits.json"),
              "embeddings_sha256": sha(data_dir / "embeddings" / ("emb_clip_b32.npz" if ek == "clip" else "emb_dinov2.npz")),
              "dev_predictions_sha256": sha(Path(a.dev) / "dev_oof_predictions.csv"),
              "bundle_sha256": sha(out / "bundle.pt"), "unfamiliar_threshold": thr, "fit_seconds": round(time.time() - t0, 1)}
    (out / "frozen.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(frozen, indent=1))
    print(json.dumps(frozen, indent=1))


if __name__ == "__main__":
    main()
