"""Embedding files: validation, and a pixel-statistics stub encoder.

  python -m src.embeddings check --emb data/real/emb_clip_b32.npz --manifest data/real/manifest.csv
  python -m src.embeddings stub  --site survey_site --out data/real/emb_stub.npz

The real CLIP and DINOv2 embeddings come from src.extract_embeddings_local and
src.part2_embed (or notebooks/extract_embeddings.ipynb, which calls the same scripts on
Colab). The stub encoder let the whole pipeline run on the real photos before the model
weights were reachable from our machine: colour histograms plus a tiny downsampled grey image. It is clearly labelled STUB and is never used for reported results.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def check(emb_path, manifest_path) -> list:
    z = np.load(emb_path, allow_pickle=True)
    ids, X = z["ids"], z["X"]
    man = pd.read_csv(manifest_path)
    problems = []
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids in embedding file")
    miss = set(man.image_id) - set(ids)
    if miss:
        problems.append(f"{len(miss)} manifest images missing from embeddings, e.g. {sorted(miss)[:3]}")
    extra = set(ids) - set(man.image_id)
    if extra:
        problems.append(f"{len(extra)} embedded images not in manifest (stale file?)")
    if not np.isfinite(X).all():
        problems.append("non-finite values")
    if np.isclose(X.std(0), 0).mean() > 0.5:
        problems.append("most dimensions are constant")
    print(f"{emb_path}: {X.shape}, encoder={z['encoder'] if 'encoder' in z else '?'}, "
          f"manifest={z['manifest'] if 'manifest' in z else '?'}, norm mean {np.linalg.norm(X, axis=1).mean():.3f}")
    return problems


def stub_encode(img: Image.Image) -> np.ndarray:
    im = img.convert("RGB").resize((64, 48))
    a = np.asarray(im, dtype=np.float32) / 255
    hist = np.concatenate([np.histogram(a[..., c], bins=16, range=(0, 1))[0] / a[..., 0].size for c in range(3)])
    grey = np.asarray(im.convert("L").resize((16, 12)), dtype=np.float32).ravel() / 255
    v = np.concatenate([hist, grey, a.mean((0, 1)), a.std((0, 1))])
    return v / (np.linalg.norm(v) + 1e-8)


def stub(site: Path, out: Path):
    man = json.loads((site / "manifest.json").read_text(encoding="utf-8"))
    ids = [im["id"] for im in man["images"]]
    X = np.stack([stub_encode(Image.open(site / im["src"])) for im in man["images"]]).astype(np.float32)
    np.savez_compressed(out, ids=np.array(ids), X=X, encoder="STUB pixel statistics", manifest=man["version"])
    print("wrote", out, X.shape)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "stub"])
    ap.add_argument("--emb"); ap.add_argument("--manifest")
    ap.add_argument("--site", default="survey_site"); ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "stub":
        stub(Path(a.site), Path(a.out)); return 0
    p = check(a.emb, a.manifest)
    for x in p:
        print("FAIL", x)
    print("PASS" if not p else f"{len(p)} problems")
    return 1 if p else 0


if __name__ == "__main__":
    sys.exit(main())
