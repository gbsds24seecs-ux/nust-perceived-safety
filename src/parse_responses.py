"""Google Sheet export (CSV) -> ratings.csv and raters.csv.

  python -m src.parse_responses --csv responses.csv --mode live --out data/real

* Google's automatic Timestamp column is dropped immediately and never used.
* Each sheet row is one snapshot; the latest (most ratings) per rater is kept.
* Only rows whose mode matches --mode are used, so test responses can never mix
  into live data.
* Exclusion rules are NOT applied here; src/ratings.py applies the pre-registered rules.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

RATING_COLS = ["image_id", "rating", "response_ms", "position", "is_attention_check",
               "attention_passed", "tab_hidden"]


def find_payload_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if "payload" in str(c).lower():
            return c
    cands = [c for c in df.columns if str(c).lower() != "timestamp"]
    if len(cands) == 1:
        return cands[0]
    raise SystemExit(f"cannot find the payload column among {list(df.columns)}")


def parse(df: pd.DataFrame, mode: str):
    df = df.drop(columns=[c for c in df.columns if str(c).strip().lower() == "timestamp"])
    col = find_payload_column(df)
    snaps, bad = [], 0
    for raw in df[col].dropna():
        try:
            p = json.loads(raw)
            if p.get("m") != mode or "rid" not in p:
                continue
            snaps.append(p)
        except (json.JSONDecodeError, TypeError):
            bad += 1
    latest = {}
    for p in snaps:
        k = p["rid"]
        if k not in latest or (p.get("n", 0), p.get("done", 0)) > (latest[k].get("n", 0), latest[k].get("done", 0)):
            latest[k] = p
    raters, ratings = [], []
    for rid, p in latest.items():
        raters.append({"rater_id": rid, "gender": p.get("g"), "consent": p.get("c"), "wave": p.get("w"),
                       "page_version": p.get("pv"), "manifest_version": p.get("mv"),
                       "completed": int(p.get("done", 0)), "n_ratings": p.get("n", 0), "sim_kind": p.get("_kind")})
        for row in p.get("r", []):
            rec = dict(zip(RATING_COLS, row))
            rec.update(rater_id=rid, gender=p.get("g"), wave=p.get("w"), completed=int(p.get("done", 0)))
            ratings.append(rec)
    ratings = pd.DataFrame(ratings, columns=["rater_id", "gender", "wave", "completed", *RATING_COLS])
    if len(ratings):
        ratings["attention_passed"] = pd.to_numeric(ratings["attention_passed"].replace("", None), errors="coerce").astype("Int64")
    stats = {"sheet_rows": int(len(df)), "snapshots_in_mode": len(snaps), "unparseable_rows": bad,
             "raters": len(latest), "completed_raters": int(sum(r["completed"] for r in raters)),
             "ratings": int(len(ratings))}
    return pd.DataFrame(raters), ratings, stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--mode", choices=["live", "test"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raters, ratings, stats = parse(pd.read_csv(a.csv, dtype=str), a.mode)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raters.to_csv(out / "raters.csv", index=False, lineterminator="\n")
    ratings.to_csv(out / "ratings.csv", index=False, lineterminator="\n")
    print(json.dumps(stats, indent=1))
    if len(raters):
        print(raters.groupby("gender")["completed"].agg(["count", "sum"]).rename(columns={"count": "raters", "sum": "completed"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
