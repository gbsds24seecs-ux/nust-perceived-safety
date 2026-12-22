"""Run the split leakage checks and write the result as a file, so the report can cite it.

Note on what this reads. The near-duplicate check compares the test zone's image
EMBEDDINGS against the development zones', because that is the only way to show that no
near-identical view straddles the split. So this check, and only this check, reads test-zone
embeddings. It reads no test-zone RATING, and produces no test-zone score: the sealed
quantity is the test zone's labels, not its pixels.

  python -m src.leakage_report --data data --out results/interim/leakage_checks.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import splits as S
from src.io_paths import CLIP, MANIFEST, find

LABELS = {
    "location_in_one_split": "No location appears in more than one split",
    "image_ids_unique": "Image ids are unique",
    "no_duplicate_files": "No two images share a file hash",
    "test_zone_not_in_dev": "Test zone is not among the development zones",
    "folds_cover_dev": "LOZO folds cover the development zones exactly",
    "no_near_duplicates_across_split": "No test-development pair with embedding cosine > 0.985",
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.data)

    man = pd.read_csv(find(d, *MANIFEST))
    sp = S.load(man, d / "splits.json")
    z = np.load(find(d, *CLIP), allow_pickle=True)
    res = S.leakage_checks(man, sp, emb=(list(z["ids"]), z["X"]))

    ok = all(p for p, _ in res.values())
    L = ["# Split leakage checks", "",
         f"Manifest hash `{sp['manifest_hash']}`, test zone **{sp['test_zone']}**, "
         f"development zones {', '.join(sp['dev_zones'])}.", "",
         "The near-duplicate row compares test-zone image embeddings against the development",
         "zones'. That is the only check here that reads anything belonging to the test zone,",
         "and it reads pixels, never ratings: the sealed quantity is the test zone's labels.", "",
         "| check | result | detail |", "|---|---|---|"]
    for k, (passed, detail) in res.items():
        L.append(f"| {LABELS.get(k, k)} | {'PASS' if passed else 'FAIL'} | {detail or '-'} |")
    L += ["", f"**{'All checks pass.' if ok else 'A CHECK FAILED.'}**", ""]
    Path(a.out).write_text(encoding="utf-8", newline="\n", data="\n".join(L))
    for k, (passed, detail) in res.items():
        print(f"{'PASS' if passed else 'FAIL'}  {k}: {detail}")
    print("wrote", a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
