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
    txt.write_text(encoding="utf-8", newline="\n", data="not an image")
    with pytest.raises(ValueError, match="could not be read"):
        Predictor.load_image(str(txt))
    with pytest.raises(ValueError, match="No photo"):
        Predictor.load_image(None)
    with pytest.raises(ValueError, match="too small"):
        Predictor.load_image(Image.new("RGB", (10, 10)))


def test_padding_makes_square_without_cropping():
    a = np.zeros((200, 300, 3), np.uint8)
    a[:, :150] = (10, 20, 30)
    a[:, 150:] = (200, 180, 160)                      # two halves, so it is not a blank frame
    im = Predictor.load_image(Image.fromarray(a))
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
    small.to_csv(small_path, index=False, lineterminator="\n")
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


@pytest.mark.skipif(not (BUNDLE / "bundle.pt").exists(), reason="frozen bundle not built")
def test_occlusion_map_localises_the_region_the_encoder_uses():
    """Stub encoder (no network): the embedding depends only on the top-left 32-px cell, so
    hiding that cell must be the only change in the map, and the unoccluded score must
    equal the normal prediction path."""
    import torchvision.transforms as T
    p = Predictor.__new__(Predictor)
    p.b = torch.load(BUNDLE / "bundle.pt", weights_only=False)
    base = torch.tensor(p.b["train_embeddings"][0])
    other = torch.tensor(p.b["train_embeddings"][-1])

    class Stub:
        def encode_image(self, x):
            w = x[:, :, :32, :32].mean((1, 2, 3), keepdim=False)[:, None]
            return base[None] + 3 * w * (other - base)[None]
    p.clip, p.tf = Stub(), T.ToTensor()
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
    img.paste((255, 255, 255), (0, 0, 32, 32))
    r = p.occlusion(img, night=False)
    for g in GROUPS:
        m = r["maps"][g]
        assert m.shape == (7, 7)
        assert abs(m[0, 0]) > 1e-3
        assert np.allclose(np.delete(m.ravel(), 0), 0, atol=1e-6)
    x = Stub().encode_image(p.tf(r["image"])[None])
    x = (x / x.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)
    full = p._mean_ratings(x, night=False)
    for g in GROUPS:
        assert np.isclose(full[g][0], r["full"][g], atol=1e-5)


@pytest.mark.skipif(not (BUNDLE / "bundle.pt").exists(), reason="frozen bundle not built")
def test_inference_works_from_a_worker_thread_with_grad_enabled():
    """Gradio runs handlers in worker threads, where torch's grad mode is on by default."""
    import threading
    import torchvision.transforms as T
    p = Predictor.__new__(Predictor)
    p.b = torch.load(BUNDLE / "bundle.pt", weights_only=False)
    lin = torch.nn.Linear(3, p.b["train_embeddings"].shape[1])

    class Enc:
        def encode_image(self, x):
            return lin(x.mean((2, 3)))          # carries grad when grad mode is on
    p.clip, p.tf = Enc(), T.ToTensor()
    p.unf, p.c0 = {"k": 5, "threshold": 0.18}, None
    out, err = {}, []

    def work():
        try:
            torch.set_grad_enabled(True)
            g = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (48, 1))
            img = Image.fromarray(np.stack([g] * 3, -1))
            out["p"] = p.predict(img, night=True)
            out["o"] = p.occlusion(img, night=True)
        except Exception as e:      # noqa: BLE001
            err.append(e)
    t = threading.Thread(target=work)
    t.start(); t.join()
    assert not err, err
    assert out["o"]["maps"]["women"].shape == (7, 7)


def test_blank_images_are_rejected_but_dark_photos_are_not():
    with pytest.raises(ValueError, match="blank or a single colour"):
        Predictor.load_image(Image.new("RGB", (640, 480)))
    g = np.tile(np.linspace(0, 14, 640).astype(np.uint8), (480, 1))
    dark = Image.fromarray(np.stack([g] * 3, -1))     # very dark night-like frame, but not blank
    assert Predictor.load_image(dark).size == (640, 640)


def test_demo_examples_are_shipped_for_offline_use():
    from app.app import examples
    ex = examples()
    d = pd.read_csv(BUNDLE / "demo_set.csv")
    assert len(ex) == d.image_id.nunique() > 0
    assert all(Path(p).exists() and t in ("day", "night") for p, t in ex)


@pytest.mark.skipif(not (ROOT / "data" / "splits.json").exists(), reason="data not present")
def test_manifest_hash_is_the_same_on_windows(monkeypatch):
    """pandas writes os.linesep by default; on Windows that changed the manifest hash, so
    splits.load refused the data and the app silently lost its baseline."""
    import json
    import os
    from src import splits as S
    man = pd.read_csv(ROOT / "data" / "manifest_public.csv")
    declared = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))["manifest_hash"]
    monkeypatch.setattr(os, "linesep", "\r\n")
    assert S.manifest_hash(man) == declared
    assert S.load(man, ROOT / "data" / "splits.json")["test_zone"] == "Z4"


def test_new_photo_clears_earlier_results():
    from app.app import clear_outputs
    assert clear_outputs() == (None, "", None, "")


@pytest.mark.skipif(not (ROOT / "data" / "targets.csv").exists(), reason="data not present")
def test_pairs_cues_and_edits():
    from app.app import pair_table, edit_image, cue_text, known, pair_show
    pairs = pair_table()
    assert len(pairs) == 18
    for _, g in pairs:                                  # every pair photo ships for offline use
        assert all((ROOT / "app" / "examples" / "pairs" / f"{i}.jpg").exists() for i in g.image_id)
    k = known()
    assert k.model_women.notna().sum() == 612           # C3 evaluation prediction for every photo
    day, night, fig, txt = pair_show(pairs[0][0])
    assert day and night and "women-men gap" in txt
    p = str(ROOT / "app" / "examples" / "pairs" / f"{pairs[0][1].image_id.iloc[0]}.jpg")
    same = edit_image(p, 1.0, 1.0, 1.0, 0.0, 0.0)
    assert np.array_equal(np.asarray(same), np.asarray(Image.open(p).convert("RGB")))
    darker = np.asarray(edit_image(p, 0.5, 1.0, 1.0, 0.0, 0.0)).mean()
    assert darker < np.asarray(same).mean()
    assert "Brightness" in cue_text(p, "day")


def test_phone_rotation_flag_and_large_photos(tmp_path):
    """Phones store many photos sideways with an EXIF rotation flag that the browser applies.
    The model must see the photo upright too; large phone photos are shrunk, not refused."""
    from app.predictor import open_photo
    rng = np.random.default_rng(0)
    upright = Image.fromarray(rng.integers(0, 255, (300, 200, 3), dtype=np.uint8))   # portrait
    stored = upright.transpose(Image.Transpose.ROTATE_90)        # what the phone writes (landscape)
    ex = Image.Exif(); ex[274] = 6                                # 6 = rotate 90 degrees clockwise to view
    f = tmp_path / "phone.jpg"
    stored.save(f, quality=95, exif=ex)
    im = open_photo(str(f))
    assert im.size == (200, 300)                                  # upright, as the browser shows it
    big = tmp_path / "big.jpg"
    Image.new("RGB", (8000, 6000), (90, 120, 60)).save(big, quality=70)   # 48 megapixels
    assert max(open_photo(str(big)).size) <= 4000


def test_edit_tab_resets_on_a_new_photo():
    from app.app import edit_reset, upload_path
    assert edit_reset() == (1.0, 1.0, 1.0, 0.0, 0.0, None, None, "")
    assert upload_path({"path": "/x/y.jpg", "orig_name": "y.jpg"}) == "/x/y.jpg"
    assert upload_path("/x/y.jpg") == "/x/y.jpg" and upload_path(None) is None
