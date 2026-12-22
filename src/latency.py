"""Prototype latency (Amendment 5): 50 timed predictions after 3 warm-up runs.

  python -m src.latency --bundle results/final_model --image <photo> --out results/final_model/latency.json
"""
import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch

from app.predictor import Predictor


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="results/final_model")
    ap.add_argument("--image", required=True)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--out", default="results/final_model/latency.json")
    a = ap.parse_args(argv)
    p = Predictor(Path(a.bundle))
    for _ in range(3):
        p.predict(a.image, night=False)
    t = np.array([p.predict(a.image, night=False)["latency_ms"] for _ in range(a.runs)])
    res = {"runs": a.runs, "median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
           "min_ms": float(t.min()), "max_ms": float(t.max()), "cpu_threads": torch.get_num_threads(),
           "cpu_count": os.cpu_count(), "machine": platform.machine(), "python": platform.python_version(),
           "torch": torch.__version__, "note": "end to end: file read, padding, CLIP embedding, 5 seed heads, familiarity check"}
    Path(a.out).write_text(encoding="utf-8", newline="\n", data=json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
