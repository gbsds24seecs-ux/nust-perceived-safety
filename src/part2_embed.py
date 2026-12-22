"""Part II embedding runs (Amendment 5): A4 DINOv2, A6 augmented copies, robustness copies,
and the cached inputs for A5 fine-tuning. One pass over the published survey images.

  python -m src.part2_embed --images <survey>/images --manifest <survey>/manifest.json \
      --data data --out data/embeddings --what check dino aug robust tokens

  check   re-extract CLIP and confirm it matches data/embeddings/emb_clip_b32.npz
  dino    A4: facebook/dinov2-base CLS embeddings (same padding)       -> emb_dinov2.npz
  aug     A6: 10 augmented CLIP copies per development image          -> emb_clip_b32_aug.npz
  robust  darker / brighter / blurred / JPEG-20 copies, dev images only -> emb_clip_b32_robust.npz
  tokens  A5: CLIP token activations before the last transformer block -> clip_b32_tokens_pre_last.npz

Augmented and perturbed copies are made only for development-zone images: the sealed test zone
never has training copies, and the robustness diagnostic runs on development folds.
Augmentation follows Amendment 2 exactly: horizontal flip, crop/zoom 80-100%, rotation up to
5 degrees; no brightness, contrast or colour change.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from src.extract_embeddings_local import pad_to_square

N_AUG = 10
ROBUST = {"darker": ("bright", 0.6), "brighter": ("bright", 1.4), "blur": ("blur", 2), "jpeg20": ("jpeg", 20)}


def load_clip():
    import open_clip
    import torchvision.transforms as T
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
    norm = [t for t in pre.transforms if isinstance(t, T.Normalize)][0]
    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(), norm])
    return model.eval(), tf


@torch.no_grad()
def clip_embed(model, tf, images, batch=32):
    out = []
    for i in range(0, len(images), batch):
        f = model.encode_image(torch.stack([tf(im) for im in images[i:i + batch]]))
        out.append((f / f.norm(dim=-1, keepdim=True)).numpy())
    return np.concatenate(out).astype(np.float32)


@torch.no_grad()
def clip_tokens_pre_last(model, tf, images, batch=32):
    v = model.visual
    out = []
    for i in range(0, len(images), batch):
        x = v._embeds(torch.stack([tf(im) for im in images[i:i + batch]]))
        for r in v.transformer.resblocks[:-1]:
            x = r(x)
        out.append(x.numpy().astype(np.float16))
    return np.concatenate(out)


def augment(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Amendment 2: flip, crop/zoom 80-100% of the side, rotation up to 5 degrees."""
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    fill = tuple(int(round(c)) for c in np.asarray(im, dtype=np.float32).reshape(-1, 3).mean(0))
    im = im.rotate(float(rng.uniform(-5, 5)), resample=Image.BICUBIC, fillcolor=fill)
    s = im.size[0]
    c = int(round(s * rng.uniform(0.8, 1.0)))
    x0, y0 = rng.integers(0, s - c + 1, size=2)
    return im.crop((int(x0), int(y0), int(x0) + c, int(y0) + c))


def perturb(im: Image.Image, kind: str, v) -> Image.Image:
    if kind == "bright":
        a = np.asarray(im, dtype=np.float32) * v
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(radius=v))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=v)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


@torch.no_grad()
def dino_embed(images, batch=32):
    import torchvision.transforms as T
    from transformers import AutoModel
    model = AutoModel.from_pretrained("facebook/dinov2-base").eval()
    tf = T.Compose([T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    out = []
    for i in range(0, len(images), batch):
        o = model(pixel_values=torch.stack([tf(im) for im in images[i:i + batch]]))
        out.append(o.pooler_output.numpy())  # layer-normed CLS token
    return np.concatenate(out).astype(np.float32)


def save(path: Path, **kw):
    np.savez_compressed(path, **kw)
    print(f"{path.name}  sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/embeddings")
    ap.add_argument("--what", nargs="+", default=["check", "dino", "aug", "robust", "tokens"])
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    test_zone = json.loads((Path(a.data) / "splits.json").read_text(encoding="utf-8"))["test_zone"]
    ids = np.array([im["id"] for im in man["images"]])
    zones = np.array([im["zone"] for im in man["images"]])
    dev = zones != test_zone
    root = Path(a.images)
    images = [pad_to_square(Image.open(root / Path(im["src"]).name).convert("RGB")) for im in man["images"]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"manifest {man['version']}: {len(ids)} images, {dev.sum()} development", flush=True)

    model, tf = load_clip() if set(a.what) & {"check", "aug", "robust", "tokens"} else (None, None)

    if "check" in a.what:
        ref = np.load(out / "emb_clip_b32.npz", allow_pickle=True)
        pos = {k: i for i, k in enumerate(ref["ids"])}
        X = clip_embed(model, tf, images)
        R = ref["X"][[pos[i] for i in ids]]
        cos = (X * R).sum(1)
        print(f"clip re-extraction vs shipped: min cosine {cos.min():.6f}, max abs diff {np.abs(X - R).max():.2e}")
        if cos.min() < 0.999:
            raise SystemExit("re-extracted CLIP embeddings do not match the shipped ones")

    if "dino" in a.what:
        save(out / "emb_dinov2.npz", ids=ids, X=dino_embed(images),
             encoder="facebook/dinov2-base CLS (pad-to-square)", manifest=man["version"])

    if "aug" in a.what:
        rng = np.random.default_rng(20261220)
        d_idx = np.where(dev)[0]
        Xs = []
        for k in range(N_AUG):                    # one round at a time keeps memory small
            Xs.append(clip_embed(model, tf, [augment(images[i], rng) for i in d_idx]))
            print(f"  aug copy {k + 1}/{N_AUG}", flush=True)
        save(out / "emb_clip_b32_aug.npz", ids=np.tile(ids[d_idx], N_AUG), X=np.concatenate(Xs),
             copy=np.repeat(np.arange(N_AUG), len(d_idx)), encoder="open_clip ViT-B-32-quickgelu openai, A6 aug",
             manifest=man["version"])

    if "robust" in a.what:
        d_idx = np.where(dev)[0]
        kw = {"ids": ids[d_idx], "manifest": man["version"]}
        for name, (kind, v) in ROBUST.items():
            kw[name] = clip_embed(model, tf, [perturb(images[i], kind, v) for i in d_idx])
            print(f"  robust {name}", flush=True)
        save(out / "emb_clip_b32_robust.npz", **kw)

    if "tokens" in a.what:
        save(out / "clip_b32_tokens_pre_last.npz", ids=ids, T=clip_tokens_pre_last(model, tf, images),
             manifest=man["version"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
