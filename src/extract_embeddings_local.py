"""Extract frozen image embeddings for the 612 published survey images (local run).

The Colab notebook (notebooks/extract_embeddings.ipynb) calls this same script.
It embeds exactly the images the raters saw: the 900-px, EXIF-free copies published in
the public survey repo, so the model and the raters see the same pixels.

Preprocessing (decision D-G): a photo is padded to a square BEFORE resizing, never
centre-cropped, so nothing at the edge of a portrait photo is thrown away. The padding
colour is the image's own mean RGB, so padding adds no brightness information that was
not already in the photo (a black bar would make portrait photos look darker than they
are, and brightness is a baseline feature in this project).

  python -m src.extract_embeddings_local --images <repo>/images --manifest <repo>/manifest.json \
      --out data/real --models clip dino

Outputs one .npz per encoder with keys ids, X, encoder, manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def pad_to_square(im: Image.Image) -> Image.Image:
    """Pad the short side with the image's mean RGB so the result is square."""
    w, h = im.size
    if w == h:
        return im
    s = max(w, h)
    fill = tuple(int(round(c)) for c in np.asarray(im, dtype=np.float32).reshape(-1, 3).mean(0))
    out = Image.new("RGB", (s, s), fill)
    out.paste(im, ((s - w) // 2, (s - h) // 2))
    return out


def load_images(paths):
    return [pad_to_square(Image.open(p).convert("RGB")) for p in paths]


@torch.no_grad()
def embed_clip(images, batch=32, device="cpu"):
    import open_clip
    import torchvision.transforms as T
    # "ViT-B-32-quickgelu", not "ViT-B-32": the OpenAI weights were trained with QuickGELU.
    # Pairing the plain architecture with pretrained="openai" builds the wrong activation and
    # open_clip only warns about it, so the embeddings would be quietly degraded.
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    model = model.eval().to(device)
    norm = [t for t in pre.transforms if isinstance(t, T.Normalize)][0]
    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm])
    out = []
    for i in range(0, len(images), batch):
        x = torch.stack([tf(im) for im in images[i:i + batch]]).to(device)
        f = model.encode_image(x)
        out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        print(f"  clip {min(i + batch, len(images))}/{len(images)}", flush=True)
    return np.concatenate(out).astype(np.float32), "open_clip ViT-B-32-quickgelu openai (pad-to-square)"


@torch.no_grad()
def embed_dino(images, batch=32, device="cpu"):
    import torchvision.transforms as T
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").eval().to(device)
    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    out = []
    for i in range(0, len(images), batch):
        x = torch.stack([tf(im) for im in images[i:i + batch]]).to(device)
        out.append(model(x).cpu().numpy())
        print(f"  dino {min(i + batch, len(images))}/{len(images)}", flush=True)
    return np.concatenate(out).astype(np.float32), "dinov2_vitb14 CLS (pad-to-square)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of published survey images")
    ap.add_argument("--manifest", required=True, help="manifest.json from the survey repo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["clip"], choices=["clip", "dino"])
    ap.add_argument("--expect-manifest", default=None, help="fail unless the manifest version matches")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args(argv)

    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    version = man["version"]
    if a.expect_manifest and version != a.expect_manifest:
        raise SystemExit(f"manifest version {version} != expected {a.expect_manifest}")
    ids = [im["id"] for im in man["images"]]
    root = Path(a.images)
    paths = [root / Path(im["src"]).name for im in man["images"]]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images listed in the manifest are not on disk, e.g. {missing[:3]}")
    print(f"manifest {version}: {len(ids)} images")

    images = load_images(paths)
    sizes = np.array([im.size for im in images])
    print(f"all square after padding: {bool((sizes[:, 0] == sizes[:, 1]).all())}")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fn = {"clip": (embed_clip, "emb_clip_b32.npz"), "dino": (embed_dino, "emb_dinov2.npz")}
    for key in a.models:
        f, name = fn[key]
        X, enc = f(images, a.batch)
        p = out / name
        np.savez_compressed(p, ids=np.array(ids), X=X, encoder=enc, manifest=version)
        print(f"{name}  shape {X.shape}  encoder {enc}")
        print(f"  sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
