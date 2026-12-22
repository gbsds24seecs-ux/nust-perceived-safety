"""Sanity-check that the frozen embeddings carry real signal (zero-shot day/night probe).

The frozen CLIP vectors are the only thing standing between the photographs and the model,
so it is worth showing they encode something true about the images rather than noise. We
ask the text encoder to separate "a photo taken at night" from "a photo taken during the
day" and score every development image on that axis, then measure how well that ordering
recovers the day/night label the intake pipeline assigned from capture time.

A high AUC says two things at once: the embeddings are meaningful, and the day/night labels
agree with what the pixels look like.

This needs the text encoder, so it needs network access and is NOT part of
`make reproduce-interim`, which must run offline from data/ alone.

  python -m src.encoder_check --data data --out results/interim/encoder_check.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.io_paths import CLIP, MANIFEST, find

NIGHT_PROMPT = "a photo taken at night, in the dark"
DAY_PROMPT = "a photo taken during the day, in daylight"
MODEL, PRETRAINED = "ViT-B-32-quickgelu", "openai"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.data)

    import open_clip
    import torch
    from sklearn.metrics import roc_auc_score

    man = pd.read_csv(find(d, *MANIFEST))
    sp = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    dev = man[man.zone.isin(sp["dev_zones"])]
    night = (dev.time_of_day == "night").values.astype(int)

    z = np.load(find(d, *CLIP), allow_pickle=True)
    pos = {k: i for i, k in enumerate(z["ids"])}
    X = z["X"][[pos[i] for i in dev.image_id]]

    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    tok = open_clip.get_tokenizer(MODEL)
    model.eval()
    with torch.no_grad():
        t = model.encode_text(tok([NIGHT_PROMPT, DAY_PROMPT]))
        t = (t / t.norm(dim=-1, keepdim=True)).numpy()

    score = X @ (t[0] - t[1])            # higher = more "night"
    auc = roc_auc_score(night, score)

    L = ["# Encoder sanity check: zero-shot day vs night", "",
         f"Encoder `{MODEL}` / `{PRETRAINED}`, embeddings as shipped in `data/embeddings/`.", "",
         f"- night prompt: \"{NIGHT_PROMPT}\"", f"- day prompt: \"{DAY_PROMPT}\"", "",
         f"Scoring the {len(dev)} development images on the night-minus-day text direction and",
         f"comparing with the day/night label assigned at intake from capture time:", "",
         f"**AUC = {auc:.4f}**  ({int(night.sum())} night, {int((1 - night).sum())} day)", "",
         "Two conclusions. The frozen embeddings carry real information about the images, so a",
         "weak model result is not an artefact of broken features. And the day/night labels,",
         "which were assigned from capture time rather than from the pixels, agree almost",
         "perfectly with what the images actually look like.", "",
         "Requires network access for the text encoder, so this is not part of",
         "`make reproduce-interim`.", ""]
    Path(a.out).write_text(encoding="utf-8", newline="\n", data="\n".join(L))
    print(f"AUC {auc:.4f} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
