"""Prototype inference: one photo in, women's and men's rating distributions out.

Uses exactly the training preprocessing (mean-RGB square padding, 224 px bicubic, CLIP
ViT-B-32-quickgelu with OpenAI weights, L2-normalised) and the frozen seed models saved by
src.final_model. Deterministic: same photo, same output.

The final model (C3) reads the scene from the pixels only; it has no time-of-day input.
The day/night choice in the app selects the time-of-day baseline (C0, fitted on the development
zones only) that is shown beside it, because on the unseen test zone C0 was the stronger model.
"""
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.extract_embeddings_local import pad_to_square
from src.models import GROUPS, Data, C0DayNight

ROOT = Path(__file__).resolve().parents[1]


def fit_baseline(data_dir: Path = ROOT / "data"):
    """C0 day/night table on the development zones (the sealed test zone is never loaded)."""
    import pandas as pd
    from src import splits as S
    from src.harness import load_data
    tz = S.load(pd.read_csv(data_dir / "manifest_public.csv"), data_dir / "splits.json")["test_zone"]
    return C0DayNight().fit(load_data(data_dir, "clip", drop_zones=(tz,)))

MAX_PIXELS = 120_000_000   # refused above this (a 108-megapixel phone photo still loads)
SHRINK_PIXELS = 16_000_000  # larger photos are shrunk first; the model only sees 224 x 224
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
MIN_STD = 1.5          # grey-level std (0-255) below which an input is blank; the darkest survey photo has 4.2


def open_photo(path_or_img):
    """Open a photo upright and in RGB; raises ValueError with a readable message.

    Phones often store a photo sideways with a rotation flag (EXIF orientation) that a browser
    applies when showing it. The flag is applied here too, so the model sees the photo the
    way the user does. Very large photos are shrunk before decoding fully."""
    if path_or_img is None:
        raise ValueError("No photo was given.")
    if isinstance(path_or_img, Image.Image):
        im = path_or_img
    else:
        try:
            im = Image.open(path_or_img)
            if im.size[0] * im.size[1] > MAX_PIXELS:
                raise ValueError(f"The photo is too large (over {MAX_PIXELS // 1_000_000} megapixels).")
            if im.size[0] * im.size[1] > SHRINK_PIXELS and im.format == "JPEG":
                im.draft("RGB", (4000, 4000))
            im.load()
        except Image.DecompressionBombError as e:
            raise ValueError(f"The photo is too large (over {MAX_PIXELS // 1_000_000} megapixels).") from e
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            raise ValueError(f"This file could not be read as a photo ({type(e).__name__}).") from e
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:               # a broken orientation tag: use the stored pixels as they are
        pass
    if im.size[0] * im.size[1] > SHRINK_PIXELS:
        im = im.copy()
        im.thumbnail((4000, 4000), Image.BICUBIC)
    return im.convert("RGB")


class Predictor:
    def __init__(self, bundle_dir: Path):
        import json
        import open_clip
        import torchvision.transforms as T
        self.b = torch.load(bundle_dir / "bundle.pt", weights_only=False)
        self.unf = json.loads((bundle_dir / "unfamiliar.json").read_text(encoding="utf-8"))
        if self.b["embedding"] != "clip":
            raise SystemExit("the prototype supports CLIP-based final models only")
        model, _, pre = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
        self.clip = model.eval()
        norm = [t for t in pre.transforms if isinstance(t, T.Normalize)][0]
        self.tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm])
        torch.set_grad_enabled(False)
        self.c0, self.c0_error = None, None
        try:
            self.c0 = fit_baseline()
        except (OSError, SystemExit, KeyError, ValueError) as e:   # the photo model still works
            self.c0_error = f"{type(e).__name__}: {e}"

    @staticmethod
    def load_image(path_or_img):
        """Open (upright, see open_photo) and validate an input, then pad it to a square
        exactly as in training; raises ValueError with a readable message."""
        im = open_photo(path_or_img)
        if min(im.size) < 32:
            raise ValueError("The photo is too small to rate (under 32 pixels on a side).")
        if float(np.asarray(im.convert("L").resize((64, 64))).std()) < MIN_STD:
            raise ValueError("The image is blank or a single colour, so there is no scene to rate.")
        return pad_to_square(im.convert("RGB"))

    @torch.no_grad()
    def embed(self, im):
        # no_grad here, not only set_grad_enabled in __init__: that flag is per thread and
        # Gradio calls handlers from worker threads.
        f = self.clip.encode_image(self.tf(im).unsqueeze(0))
        return (f / f.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)

    @torch.no_grad()
    def _mean_ratings(self, X, night: bool):
        """Expected rating per group for a batch of embeddings, averaged over the seed models."""
        n = len(X)
        nan5 = np.full((n, 5), np.nan)
        d = Data(np.arange(n).astype(str), X, np.full(n, np.nan), np.full(n, int(night)),
                 {g: nan5 for g in GROUPS + ["all"]}, {g: np.zeros(n, bool) for g in GROUPS + ["all"]},
                 {g: np.full(n, np.nan) for g in GROUPS + ["all"]})
        ps = [m.predict(d) for m in self.b["models"]]
        return {g: np.mean([p.dist[g] @ np.arange(1, 6) for p in ps], 0) for g in GROUPS}

    @torch.no_grad()
    def occlusion(self, path_or_img, night: bool, grid: int = 7):
        """Occlusion sensitivity: grey out each cell of a grid x grid layout (7 x 7 = the 32-px
        patches CLIP ViT-B/32 sees) with the photo's mean colour and record how much each
        group's expected rating changes. Positive = that region raises the predicted safety
        rating. This explains the MODEL's output, not why raters gave their ratings."""
        im = self.load_image(path_or_img).resize((224, 224), Image.BICUBIC)
        a = np.asarray(im).copy()
        fill = a.reshape(-1, 3).mean(0).astype(a.dtype)
        c = 224 // grid
        ims = [im]
        for i in range(grid):
            for j in range(grid):
                b = a.copy()
                b[i * c:(i + 1) * c, j * c:(j + 1) * c] = fill
                ims.append(Image.fromarray(b))
        f = self.clip.encode_image(torch.stack([self.tf(x) for x in ims]))
        X = (f / f.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)
        m = self._mean_ratings(X, night)
        maps = {g: (m[g][0] - m[g][1:]).reshape(grid, grid) for g in GROUPS}
        return {"image": im, "maps": maps, "full": {g: float(m[g][0]) for g in GROUPS}}

    @torch.no_grad()
    def predict(self, path_or_img, night: bool):
        t0 = time.perf_counter()
        im = self.load_image(path_or_img)
        x = self.embed(im)
        nan5 = np.full((1, 5), np.nan)
        d = Data(np.array(["input"]), x, np.array([np.nan]), np.array([int(night)]),
                 {g: nan5 for g in GROUPS + ["all"]}, {g: np.array([False]) for g in GROUPS + ["all"]},
                 {g: np.array([np.nan]) for g in GROUPS + ["all"]})
        ps = [m.predict(d) for m in self.b["models"]]
        dist = {g: np.mean([p.dist[g][0] for p in ps], 0) for g in GROUPS}
        spread = {g: float(np.std([p.mean[g][0] for p in ps])) for g in GROUPS}
        mean = {g: float(dist[g] @ np.arange(1, 6)) for g in GROUPS}
        dist_nn = float(1 - np.sort(x @ self.b["train_embeddings"].T, 1)[0, -self.unf["k"]:].mean())
        base = None
        if self.c0 is not None:
            base = {g: float(self.c0.tab[g, int(night)][0]) for g in GROUPS}
        return {"dist": dist, "baseline": base, "mean": mean, "gap": mean["men"] - mean["women"], "seed_sd": spread,
                "nn_distance": dist_nn, "unfamiliar": dist_nn > self.unf["threshold"],
                "threshold": self.unf["threshold"], "latency_ms": (time.perf_counter() - t0) * 1000}
