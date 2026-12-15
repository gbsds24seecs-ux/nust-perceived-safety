"""Where a data file lives.

The same analysis code runs in two places: the team's private working directory, whose
files keep their working names (manifest.csv, ratings_clean.csv, emb_clip_b32.npz at the
top level), and this repository's published data/ directory, whose files carry the release
names (manifest_public.csv, ratings_long.csv, embeddings/emb_clip_b32.npz). Rather than
keep two code paths, every module asks for a file by its candidate names and takes the
first that exists.
"""
from pathlib import Path

MANIFEST = ("manifest.csv", "manifest_public.csv")
RATINGS = ("ratings_clean.csv", "ratings_long.csv")
CLIP = ("emb_clip_b32.npz", "embeddings/emb_clip_b32.npz")
DINO = ("emb_dinov2.npz", "embeddings/emb_dinov2.npz")


def find(d, *names) -> Path:
    d = Path(d)
    for n in names:
        if (d / n).exists():
            return d / n
    raise SystemExit(f"none of {names} found in {d}")
