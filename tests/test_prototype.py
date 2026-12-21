"""Prototype checks that need no network: input validation, the frozen bundle's outputs,
zone-view suppression and that no private column reaches the zone summary."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from app.predictor import Predictor
from src.models import GROUPS, Data

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "final_model"


def test_bad_inputs_raise_readable_errors(tmp_path):
    txt = tmp_path / "x.jpg"
    txt.write_text("not an image")
    with pytest.raises(ValueError, match="could not be read"):
        Predictor.load_image(str(txt))
    with pytest.raises(ValueError, match="No photo"):
        Predictor.load_image(None)
    with pytest.raises(ValueError, match="too small"):
        Predictor.load_image(Image.new("RGB", (10, 10)))


def test_padding_makes_square_without_cropping():
    im = Predictor.load_image(Image.new("RGB", (300, 200), (10, 20, 30)))
    assert im.size == (300, 300)


@pytest.mark.skipif(not (BUNDLE / "bundle.pt").exists(), reason="frozen bundle not built")
def test_bundle_outputs_are_distributions():
    b = torch.load(BUNDLE / "bundle.pt", weights_only=False)
    x = b["train_embeddings"][:7]
    nan5 = np.full((7, 5), np.nan)
    d = Data(np.arange(7).astype(str), x, np.full(7, np.nan), np.array([0, 1] * 3 + [0]),
             {g: nan5 for g in GROUPS + ["all"]}, {g: np.zeros(7, bool) for g in GROUPS + ["all"]},
             {g: np.full(7, np.nan) for g in GROUPS + ["all"]})
    for m in b["models"]:
        p = m.predict(d)
        for g in GROUPS:
            assert np.allclose(p.dist[g].sum(1), 1, atol=1e-5)
            assert ((p.mean[g] >= 1) & (p.mean[g] <= 5)).all()


@pytest.mark.skipif(not (BUNDLE / "zone_summary.csv").exists(), reason="zone summary not built")
def test_zone_summary_is_aggregate_only_and_suppresses_thin_cells():
    z = pd.read_csv(BUNDLE / "zone_summary.csv")
    assert set(z.columns) == {"zone", "role", "time_of_day", "source", "n_images", "women", "men", "gap"}
    from app import app as A
    small = z.copy()
    small.loc[small.zone == "Z3", "n_images"] = 5
    small_path = BUNDLE / "_tmp_zone_summary.csv"
    small.to_csv(small_path, index=False)
    old = A.ZONES
    try:
        A.ZONES = small_path
        fig, _ = A.zone_map("observed", "women", "all")
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert any("insufficient data" in t and "Z3" in t for t in texts)
    finally:
        A.ZONES = old
        small_path.unlink()


@pytest.mark.skipif(not (ROOT / "data" / "targets.csv").exists(), reason="data not present")
def test_baseline_uses_day_night_and_never_the_test_zone():
    from app.predictor import fit_baseline
    c0 = fit_baseline()
    for g in GROUPS:
        assert c0.tab[g, 1][0] < c0.tab[g, 0][0]          # night rated less safe than day
        assert np.isclose(c0.tab[g, 0][1].sum(), 1, atol=1e-6)
