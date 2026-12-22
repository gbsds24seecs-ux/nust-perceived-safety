"""Unfamiliar-input flag on inputs that are not campus photographs.

  python -m src.unfamiliar_checks --attention <survey>/attention --out results/final_model/unfamiliar_checks.json

Runs the frozen prototype on the survey's two attention-check screens and on two synthetic
inputs (a horizontal grey gradient and an all-black frame) and records the 5-NN cosine
distance, whether the flag fires, and whether the input is rejected outright.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.predictor import Predictor


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="results/final_model")
    ap.add_argument("--attention", required=True, help="folder with the survey's attention-check images")
    ap.add_argument("--out", default="results/final_model/unfamiliar_checks.json")
    a = ap.parse_args(argv)
    p = Predictor(Path(a.bundle))
    grad = np.stack([np.tile(np.linspace(0, 255, 640, dtype=np.uint8), (480, 1))] * 3, -1)
    inputs = [(f"attention_check/{f.name}", f) for f in sorted(Path(a.attention).iterdir())]
    inputs += [("synthetic/gradient", Image.fromarray(grad)), ("synthetic/all_black", Image.new("RGB", (640, 480)))]
    res = {"threshold": p.unf["threshold"], "k": p.unf["k"], "inputs": {}}
    for name, x in inputs:
        try:
            r = p.predict(x, night=False)
            res["inputs"][name] = {"nn_distance": round(r["nn_distance"], 4), "flagged": bool(r["unfamiliar"])}
        except ValueError as e:
            res["inputs"][name] = {"rejected": str(e)}
    Path(a.out).write_text(encoding="utf-8", newline="\n", data=json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
