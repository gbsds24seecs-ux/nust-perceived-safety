"""Prototype inference: one photo in, women's and men's rating distributions out.

Uses exactly the training preprocessing (mean-RGB square padding, 224 px bicubic, CLIP
ViT-B-32-quickgelu with OpenAI weights, L2-normalised) and the frozen seed models saved by
src.final_model. Deterministic: same photo, same output.
"""
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from src.extract_embeddings_local import pad_to_square
from src.models import GROUPS, Data

MAX_PIXELS = 40_000_000


class Predictor:
    def __init__(self, bundle_dir: Path):
        import json
        import open_clip
        import torchvision.transforms as T
        self.b = torch.load(bundle_dir / "bundle.pt", weights_only=False)
        self.unf = json.loads((bundle_dir / "unfamiliar.json").read_text())
        if self.b["embedding"] != "clip":
            raise SystemExit("the prototype supports CLIP-based final models only")
        model, _, pre = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
        self.clip = model.eval()
        norm = [t for t in pre.transforms if isinstance(t, T.Normalize)][0]
        self.tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm])
        torch.set_grad_enabled(False)

    @staticmethod
    def load_image(path_or_img):
        """Open and validate an input; raises ValueError with a readable message."""
        if path_or_img is None:
            raise ValueError("No photo was given.")
        if isinstance(path_or_img, Image.Image):
            im = path_or_img
        else:
            try:
                im = Image.open(path_or_img)
                im.load()
            except (UnidentifiedImageError, OSError) as e:
                raise ValueError(f"This file could not be read as a photo ({type(e).__name__}).") from e
        if im.size[0] * im.size[1] > MAX_PIXELS:
            raise ValueError("The photo is too large (over 40 megapixels).")
        if min(im.size) < 32:
            raise ValueError("The photo is too small to rate (under 32 pixels on a side).")
        return pad_to_square(im.convert("RGB"))

    def embed(self, im):
        f = self.clip.encode_image(self.tf(im).unsqueeze(0))
        return (f / f.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)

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
        return {"dist": dist, "mean": mean, "gap": mean["men"] - mean["women"], "seed_sd": spread,
                "nn_distance": dist_nn, "unfamiliar": dist_nn > self.unf["threshold"],
                "threshold": self.unf["threshold"], "latency_ms": (time.perf_counter() - t0) * 1000}
