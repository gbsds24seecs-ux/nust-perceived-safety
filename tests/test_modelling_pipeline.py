"""Splits, ratings and harness tests on a small synthetic campus (runs in under a minute)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import harness, ratings, splits
from src.models import Data, make
from src.parse_responses import parse
from src.synth_campus import build


@pytest.fixture(scope="module")
def campus(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    build(d, n_raters=220, per_rater=60, seed=3)
    raters, rr, _ = parse(pd.read_csv(d / "sheet_export.csv", dtype=str), "test")
    raters.to_csv(d / "raters.csv", index=False, lineterminator="\n"); rr.to_csv(d / "ratings.csv", index=False)
    splits.declare(pd.read_csv(d / "manifest.csv"), "Z4", "test", d / "splits.json")
    ratings.run(d, d / "manifest.csv", reps=20)
    return d


def test_split_locked_and_leak_free(campus):
    man = pd.read_csv(campus / "manifest.csv")
    with pytest.raises(SystemExit):
        splits.declare(man, "Z2", "again", campus / "splits.json")         # locked
    d = splits.load(man, campus / "splits.json")
    z = np.load(campus / "emb_clip_b32.npz", allow_pickle=True)
    assert all(ok for ok, _ in splits.leakage_checks(man, d, (z["ids"], z["X"])).values())
    with pytest.raises(SystemExit):                                         # manifest change detected
        splits.load(man.assign(zone=np.where(man.zone == "Z1", "Z2", man.zone)), campus / "splits.json")


def test_leakage_check_catches_straddling_location():
    man = pd.DataFrame({"image_id": ["a", "b"], "location_id": ["L1", "L1"], "zone": ["Z1", "Z2"],
                        "time_of_day": ["day", "night"]})
    d = {"test_zone": "Z2", "dev_zones": ["Z1"], "lozo_folds": ["Z1"]}
    assert not splits.leakage_checks(man, d)["location_in_one_split"][0]


def test_exclusions_hit_only_bad_raters(campus):
    r = pd.read_csv(campus / "rater_exclusions.csv")
    honest = r[r.sim_kind == "ok"]
    assert (honest.excluded.fillna("") == "").all()
    for kind, rule in [("straight", "R4_straightline")]:  # R3 speeder rule switched off 12 Dec 2026
        assert (r[r.sim_kind == kind].excluded == rule).all()


def test_targets_are_distributions(campus):
    t = pd.read_csv(campus / "targets.csv")
    for g in ["women", "men", "all"]:
        p = t[[f"p{k}_{g}" for k in range(1, 6)]].dropna()
        assert np.allclose(p.sum(axis=1), 1)
        assert (t.loc[t[f"valid_{g}"], f"n_{g}"] >= 10).all()


def test_h1_recovers_planted_night_gap(campus):
    d = harness.load_data(campus, "clip")
    h = harness.h1_analysis(d, n=200)
    truth = json.loads((campus / "truth.json").read_text(encoding="utf-8"))
    assert h["night_minus_day"]["ci95"][0] > 0                       # night gap larger, CI excludes 0
    assert abs(h["gap_night"]["estimate"] - truth["mean_gap_night"]) < 0.1


def test_c3_learns_gap_that_c2_cannot(campus):
    d = harness.load_data(campus, "clip")
    tr, te = np.where(d.zone != "Z4")[0], np.where(d.zone == "Z4")[0]
    fit = lambda c, **hp: make(c)[0]().fit(d.subset(tr), seed=0, epochs=200, **hp).predict(d.subset(te))
    m2, m3 = harness.metrics(fit("C2"), d.subset(te)), harness.metrics(fit("C3", lam=0.01), d.subset(te))
    assert m3["gap_mae"] < m2["gap_mae"]
    assert m3["spearman_women"] > 0.7


def test_bootstrap_resamples_locations_together(campus):
    d = harness.load_data(campus, "clip").subset(np.arange(60))
    from src.models import Pred
    p = Pred({g: d.mean[g] + 0.1 for g in ["women", "men"]})
    b = harness.location_bootstrap({"x": p}, d, n=50)["x"]
    assert np.allclose(b.mae_women, 0.1)                               # constant error -> zero-width CI


def test_R0_drops_research_test_rater_and_off_manifest_ratings(campus, monkeypatch):
    """R0 (Amendment 4): the research team's own rater is excluded, and any rating of an
    image outside the current manifest is dropped even if its rater survives every rule."""
    raters = pd.read_csv(campus / "raters.csv")
    rr = pd.read_csv(campus / "ratings.csv")
    man_ids = pd.read_csv(campus / "manifest.csv").image_id.tolist()

    # pick a rater who is NOT excluded by any existing rule, and treat them as the team's own
    base_r, base_kept, base_log = ratings.apply_exclusions(raters, rr, manifest_ids=man_ids)
    victim = base_r.loc[base_r.excluded == "", "rater_id"].iloc[0]
    monkeypatch.setattr(ratings, "RESEARCH_RATER_IDS", (victim,))

    r2, kept2, log2 = ratings.apply_exclusions(raters, rr, manifest_ids=man_ids)
    assert r2.loc[r2.rater_id == victim, "excluded"].iloc[0] == "R0_research_test_rater"
    assert victim not in set(kept2.rater_id)
    assert log2["raters_kept"] == base_log["raters_kept"] - 1
    assert log2["excluded_by_rule"]["R0_research_test_rater"] == 1

    # an off-manifest rating is dropped, and is counted
    rr_extra = pd.concat([rr, rr.iloc[[0]].assign(image_id="img_not_in_manifest")], ignore_index=True)
    monkeypatch.setattr(ratings, "RESEARCH_RATER_IDS", ())
    _, kept3, log3 = ratings.apply_exclusions(raters, rr_extra, manifest_ids=man_ids)
    assert "img_not_in_manifest" not in set(kept3.image_id)
    assert log3["ratings_dropped_off_manifest"] == 1


def test_dev_only_mode_never_touches_the_test_zone(campus, tmp_path, monkeypatch):
    """D-B: in dev-only mode the sealed test zone must not be loaded, scored or plotted.

    The check is made at the source: src.models.Data is wrapped so that every Data object
    built during the run records its image ids, and the test zone's ids must appear in none
    of them. Outputs are checked too, so a test-zone image cannot reach a table or a figure.
    """
    man = pd.read_csv(campus / "manifest.csv")
    d_split = json.loads((campus / "splits.json").read_text(encoding="utf-8"))
    test_ids = set(man.image_id[man.zone == d_split["test_zone"]])
    assert test_ids, "fixture must have a non-empty test zone"

    seen = []
    real_data = harness.Data

    class SpyData(real_data):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(set(np.asarray(self.ids).tolist()))

    monkeypatch.setattr(harness, "Data", SpyData)

    out = tmp_path / "devonly"
    table, report = harness.run(campus, ["C0", "C3"], out, n_boot=50, seeds=[0], dev_only=True)

    assert report["mode"] == "dev_only" and report["test_zone_evaluated"] is False
    assert seen, "no Data object was built"
    leaked = set().union(*seen) & test_ids
    assert not leaked, f"{len(leaked)} test-zone images were loaded in dev-only mode"

    # and nothing test-zone reached the written outputs
    preds_out = pd.read_csv(out / "dev_oof_predictions.csv")
    assert not set(preds_out.image_id) & test_ids
    assert (out / "dev_metrics.csv").exists() and not (out / "test_metrics.csv").exists()
    assert "test zone sealed" in (out / "results.md").read_text(encoding="utf-8")
    # every development image got an out-of-fold prediction
    dev_ids = set(man.image_id[man.zone != d_split["test_zone"]])
    assert set(preds_out.image_id) == dev_ids & set(preds_out.image_id)
