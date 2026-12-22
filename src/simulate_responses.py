"""Simulated survey responses for TESTING ONLY. Never submit these to the live form.

Writes a CSV in exactly the shape a Google Sheet export has (a Timestamp column plus
the payload column), with every snapshot marked mode 'test' and rater IDs prefixed
'SIM'. Photo allocation uses the real browser code (via Node), so sequences match
what raters would see. Ratings come from a model with planted, known effects so the
analysis can be checked against the truth:

  latent safety per location ~ N(0, 1); night shifts it down by NIGHT;
  women rate lower by GAP_DAY by day and GAP_NIGHT at night;
  darker photos rate lower (BRIGHT per unit brightness, centred);
  rater leniency ~ N(0, 0.3); ordinal cut points map to 1..5.
Bad raters are mixed in: speeders, straight-liners, attention-check failers, dropouts.

  python -m src.simulate_responses --manifest survey_site/manifest.json \
      --private data/placeholder/manifest.csv --raters 300 --per-rater 100 \
      --out data/sim/sheet_export.csv
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

TRUTH = {"NIGHT": 0.8, "GAP_DAY": 0.15, "GAP_NIGHT": 0.45, "BRIGHT": 1.2, "LENIENCY_SD": 0.3, "NOISE_SD": 0.7,
         "CUTS": [-1.5, -0.5, 0.5, 1.5]}


RATER_KINDS = ["ok", "speeder", "straight", "inattentive", "dropout"]
RATER_KIND_P = [0.85, 0.04, 0.03, 0.04, 0.04]


def make_sheet_rows(seqs, rate, rng, share_women=0.45, save_every=10, leniency_sd=0.3, kind_p=RATER_KIND_P):
    """Turn allocation sequences into Sheet-shaped snapshot rows, exactly as the page posts them.

    rate(image_id, gender, leniency) -> int 1..5 gives an honest rater's answer.
    Bad raters are mixed in with probabilities kind_p (speeders, straight-liners,
    attention-check failers, dropouts) so the exclusion rules have something to catch.
    """
    rows = []
    for s in seqs:
        u = rng.random()
        g = "woman" if u < share_women else ("man" if u < 0.95 else "na")
        kind = rng.choice(RATER_KINDS, p=kind_p)
        len_seen = len(s["seq"]) if kind != "dropout" else int(rng.integers(5, len(s["seq"])))
        lenient = rng.normal(0, leniency_sd)
        fixed = int(rng.integers(1, 6))
        r = []
        for pos, it in enumerate(s["seq"][:len_seen], start=1):
            if it["ac"]:
                v = it["expect"] if kind != "inattentive" else int(rng.integers(1, 6))
                ms = int(rng.lognormal(7.6, 0.4)) if kind != "speeder" else int(rng.uniform(250, 900))
                r.append([it["id"], v, ms, pos, 1, int(v == it["expect"]), 0])
                continue
            v = rate(it["id"], g, lenient)
            ms = int(rng.lognormal(7.9, 0.5))
            if kind == "straight":
                v = fixed
            if kind == "speeder":
                ms = int(rng.uniform(250, 900))
            r.append([it["id"], v, ms, pos, 0, "", int(rng.random() < 0.02)])
        cut_points = list(range(save_every, len(r) + 1, save_every))
        if not cut_points or cut_points[-1] != len(r):
            cut_points.append(len(r))
        for c in cut_points:
            done = int(kind != "dropout" and c == len(r))
            payload = {"v": 1, "m": "test", "rid": s["rid"], "g": g, "c": 1, "w": 1, "pv": "sim",
                       "mv": "sim", "done": done, "n": c, "r": r[:c], "_kind": kind}
            rows.append({"Timestamp": "SIMULATED", "payload": json.dumps(payload, separators=(",", ":"))})
    return rows


def allocate_with_node(manifest_json, n_raters, per_rater, prefix):
    proc = subprocess.run(["node", str(Path(__file__).parent.parent / "tests" / "allocation_cli.js"),
                           str(manifest_json), str(n_raters), str(per_rater), prefix],
                          capture_output=True, text=True, check=True)
    return [json.loads(l) for l in proc.stdout.splitlines() if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="survey_site/manifest.json")
    ap.add_argument("--private", required=True, help="private manifest.csv (for location, zone, brightness)")
    ap.add_argument("--raters", type=int, default=300)
    ap.add_argument("--per-rater", type=int, default=100)
    ap.add_argument("--share-women", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)

    man = pd.read_csv(a.private).set_index("image_id")
    locs = man["location_id"].unique()
    latent = dict(zip(locs, rng.normal(0, 1, len(locs))))
    bmean = man["brightness_mean"].mean()
    seqs = allocate_with_node(a.manifest, a.raters, a.per_rater, "SIM")

    def rate(image_id, g, lenient):
        m = man.loc[image_id]
        night = m["time_of_day"] == "night"
        z = latent[m["location_id"]] - TRUTH["NIGHT"] * night + TRUTH["BRIGHT"] * (m["brightness_mean"] - bmean)
        if g == "woman":
            z -= TRUTH["GAP_NIGHT"] if night else TRUTH["GAP_DAY"]
        z += lenient + rng.normal(0, TRUTH["NOISE_SD"])
        return 1 + int(np.searchsorted(TRUTH["CUTS"], z))

    rows = make_sheet_rows(seqs, rate, rng, a.share_women, a.save_every, TRUTH["LENIENCY_SD"])
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Timestamp", "payload"]); w.writeheader(); w.writerows(rows)
    (out.parent / "sim_truth.json").write_text(encoding="utf-8", newline="\n", data=json.dumps({**TRUTH, "seed": a.seed, "raters": a.raters}, indent=1))
    print(f"wrote {len(rows)} simulated sheet rows for {len(seqs)} raters to {out}")


if __name__ == "__main__":
    main()
