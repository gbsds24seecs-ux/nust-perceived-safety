"""Ratings pipeline: pre-registered exclusions -> per-image, per-group targets -> noise ceiling.

  python -m src.ratings --dir data/real            # reads raters.csv, ratings.csv; writes targets.csv etc.

Exclusion rules (pre-registered 2026-12-06; the last two are amendments recorded on
2026-12-09, before any real rating exists; see PREREGISTRATION.md, Amendment 1):
  R0 research team's own test rater                    -> drop rater            [amendment 4]
  R1 consent missing                                   -> drop rater
  R2 failed both attention checks                      -> drop rater
  R3 mean response time on photos < 2000 ms            -> drop rater (speeder)   [OFF since 12 Dec]
  R4 the same rating on every photo                    -> drop rater (straight-liner)
  R5 fewer than 10 photo ratings (dropout)             -> drop rater            [amendment]
  R6 single rating with response time > 60 s           -> drop that rating only [amendment; OFF since 12 Dec]
'Prefer not to say' raters count toward the all-rater target, not toward either group.

Targets per image and group (women, men, all): counts c1..c5, n, mean, sd, distribution
p1..p5, and valid = n >= MIN_PER_GROUP (10). gap = mean_men - mean_women when both are valid.

Noise ceiling: raters of a group are split at random into halves; per-image means in each
half are correlated (Spearman) over images with >= 3 ratings in both halves; Spearman-Brown
corrects that to the reliability rho of the full-size mean. A perfect model (one that knew
each image's true mean) would correlate with the observed, noisy means at about sqrt(rho),
so sqrt(rho) is the ceiling printed beside model scores. Repeated 200 times; the mean and
2.5/97.5 percentiles are reported. The same is done for the women-men gap.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GROUPS = {"women": ["woman"], "men": ["man"], "all": ["woman", "man", "na", "prefer_not", "other"]}
MIN_PER_GROUP = 10
SPEED_MS, MAX_MS, MIN_RATINGS = 2000, 60000, 10
# 12 Dec 2026 (final team decision, 18:28): response time is not recorded or used. R3 and R6
# are off for every rater, including the one who answered before the change.
USE_RESPONSE_TIME = False

# R0 (Amendment 4, 14 Dec 2026). The research team ran one rater through the live survey
# themselves on 12 Dec at 15:19-15:21, on the previous manifest (9cafe128582e), before the
# 44 blurry night photos were removed. A member of the research team is not an independent
# respondent, so this rater is excluded. It is the only rater on a manifest other than
# bd6187bb70f4, and the only source of ratings for images no longer in the manifest.
RESEARCH_RATER_IDS = ("c56a9a72f7a9091f",)


def apply_exclusions(raters: pd.DataFrame, ratings: pd.DataFrame, manifest_ids=None):
    photo = ratings[ratings.is_attention_check.astype(int) == 0]
    ac = ratings[ratings.is_attention_check.astype(int) == 1]
    per = photo.groupby("rater_id").agg(n=("rating", "size"), mean_ms=("response_ms", "mean"),
                                        n_distinct=("rating", "nunique"))
    acs = ac.groupby("rater_id").agg(ac_seen=("rating", "size"),
                                     ac_failed=("attention_passed", lambda s: int((s.astype(float) == 0).sum())))
    r = raters.set_index("rater_id").join(per).join(acs).fillna({"n": 0, "ac_seen": 0, "ac_failed": 0})
    reasons = pd.Series("", index=r.index)

    def flag(mask, code):
        nonlocal reasons
        reasons = reasons.where(~(mask & (reasons == "")), code)
    flag(pd.Series(r.index.isin(RESEARCH_RATER_IDS), index=r.index), "R0_research_test_rater")
    flag(r.consent.astype(float) != 1, "R1_consent")
    flag((r.ac_seen >= 2) & (r.ac_failed >= 2), "R2_attention")
    if USE_RESPONSE_TIME:
        flag(r.mean_ms.notna() & (r.mean_ms < SPEED_MS), "R3_speeder")
    flag((r.n_distinct == 1) & (r.n >= MIN_RATINGS), "R4_straightline")
    flag(r.n < MIN_RATINGS, "R5_too_few")
    r["excluded"] = reasons
    keep = r.index[r.excluded == ""]
    kept = photo[photo.rater_id.isin(keep)]
    long = (kept.response_ms.astype(float) > MAX_MS) if USE_RESPONSE_TIME else pd.Series(False, index=kept.index)
    kept = kept[~long]
    # Any rating of an image that is not in the current manifest is dropped (Amendment 4):
    # the 44 blurry night photos were removed on 12 Dec, so ratings of them no longer have
    # a target image. In practice these come only from the R0 rater, who is already out.
    off_manifest = 0
    if manifest_ids is not None:
        in_man = kept.image_id.isin(set(manifest_ids))
        off_manifest = int((~in_man).sum())
        kept = kept[in_man]
    log = {"raters_in": int(len(r)), "raters_kept": int(len(keep)),
           "excluded_by_rule": r.excluded[r.excluded != ""].value_counts().to_dict(),
           "ratings_dropped_R6_over_60s": int(long.sum()),
           "ratings_dropped_off_manifest": off_manifest, "photo_ratings_kept": int(len(kept)),
           "kept_by_gender": r.loc[keep, "gender"].value_counts().to_dict(),
           "share_women_of_kept": round(float((r.loc[keep, "gender"] == "woman").mean()), 3),
           "tab_hidden_ratings_kept": int(kept.tab_hidden.astype(int).sum())}
    return r.reset_index(), kept, log


def image_targets(kept: pd.DataFrame, image_ids=None) -> pd.DataFrame:
    out = []
    ids = sorted(set(kept.image_id)) if image_ids is None else list(image_ids)
    for gname, members in GROUPS.items():
        sub = kept[kept.gender.isin(members)]
        cnt = sub.groupby(["image_id", "rating"]).size().unstack(fill_value=0).reindex(columns=range(1, 6), fill_value=0)
        cnt = cnt.reindex(ids, fill_value=0)
        n = cnt.sum(axis=1)
        p = cnt.div(n.replace(0, np.nan), axis=0)
        mean = (p * np.arange(1, 6)).sum(axis=1).where(n > 0)
        sd = np.sqrt((p * (np.arange(1, 6) - mean.values[:, None]) ** 2).sum(axis=1)).where(n > 0)
        df = pd.DataFrame({f"n_{gname}": n, f"mean_{gname}": mean, f"sd_{gname}": sd,
                           f"valid_{gname}": n >= MIN_PER_GROUP}, index=ids)
        for k in range(1, 6):
            df[f"p{k}_{gname}"] = p[k]
        out.append(df)
    t = pd.concat(out, axis=1)
    t["gap"] = (t.mean_men - t.mean_women).where(t.valid_men & t.valid_women)
    t.index.name = "image_id"
    return t.reset_index()


def _half_means(sub, rng):
    # sorted, not .unique(): the draw must not depend on the order rows happen to sit in
    # the file, so that the published ratings_long.csv and the private working copy give
    # byte-identical reliability figures.
    raters = np.sort(sub.rater_id.unique())
    half = set(rng.permutation(raters)[: len(raters) // 2])
    h = sub.rater_id.isin(half)
    a = sub[h].groupby("image_id").rating.agg(["mean", "size"])
    b = sub[~h].groupby("image_id").rating.agg(["mean", "size"])
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    return j[(j.size_a >= 3) & (j.size_b >= 3)]


def _summ(rel):
    rel = np.asarray(rel)
    ceil = np.sqrt(np.clip(rel, 0, None))
    return {"reliability": float(rel.mean()), "spearman_ceiling": float(ceil.mean()),
            "lo": float(np.percentile(ceil, 2.5)), "hi": float(np.percentile(ceil, 97.5)), "reps": len(rel)}


def noise_ceiling(kept: pd.DataFrame, reps=200, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    sb = lambda r: 2 * r / (1 + r)
    res = {}
    for g in ["women", "men", "all"]:
        sub = kept[kept.gender.isin(GROUPS[g])]
        rs = []
        for _ in range(reps):
            j = _half_means(sub, rng)
            if len(j) > 10:
                rs.append(sb(spearmanr(j.mean_a, j.mean_b)[0]))
        res[g] = _summ(rs) if rs else None
    rs = []
    for _ in range(reps):
        jw = _half_means(kept[kept.gender == "woman"], rng)
        jm = _half_means(kept[kept.gender == "man"], rng)
        j = jw.join(jm, lsuffix="_w", rsuffix="_m", how="inner")
        if len(j) > 10:
            rs.append(sb(spearmanr(j.mean_a_m - j.mean_a_w, j.mean_b_m - j.mean_b_w)[0]))
    res["gap"] = _summ(rs) if rs else None
    return res


def run(d: Path, manifest_path=None, reps=200):
    raters = pd.read_csv(d / "raters.csv")
    ratings = pd.read_csv(d / "ratings.csv")
    ids = pd.read_csv(manifest_path).image_id.tolist() if manifest_path else None
    r, kept, log = apply_exclusions(raters, ratings, manifest_ids=ids)
    t = image_targets(kept, ids)
    nc = noise_ceiling(kept, reps)
    log["images"] = int(len(t))
    for g in ["women", "men", "all"]:
        log[f"images_valid_{g}"] = int(t[f"valid_{g}"].sum())
        log[f"images_dropped_{g}"] = int((~t[f"valid_{g}"]).sum())
    log["median_ratings_per_image"] = {g: float(t[f"n_{g}"].median()) for g in ["women", "men", "all"]}
    log["noise_ceiling"] = nc
    r.to_csv(d / "rater_exclusions.csv", index=False, lineterminator="\n")
    kept.to_csv(d / "ratings_clean.csv", index=False, lineterminator="\n")
    t.to_csv(d / "targets.csv", index=False, lineterminator="\n")
    (d / "ratings_report.json").write_text(encoding="utf-8", newline="\n", data=json.dumps(log, indent=1, default=str))
    return r, kept, t, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args(argv)
    *_, log = run(Path(a.dir), a.manifest, a.reps)
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
