"""Figure: one example field per MoA, channels merged (DAPI blue, tubulin green, actin red).

Transparent background and grey text, so it reads on GitHub's light and dark themes.

    python scripts/plot_examples.py --index data/raw/index_subset.csv --root data/raw --out docs/figures/moa_examples.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cellmoa.images import load_field, normalize
from cellmoa.metadata import image_paths


def to_rgb(img: np.ndarray) -> np.ndarray:
    dapi, tub, act = img
    return np.clip(np.stack([act, tub, dapi], axis=-1), 0, 1)


def best_crop(img: np.ndarray, size: int, step: int = 64) -> np.ndarray:
    """The size x size window with the most nuclei signal, so no panel is empty."""
    h, w = img.shape[1:]
    best, best_score = (0, 0), -1.0
    for y in range(0, h - size + 1, step):
        for x in range(0, w - size + 1, step):
            score = float((img[0, y:y + size, x:x + size] > 0.3).mean())
            if score > best_score:
                best, best_score = (y, x), score
    y, x = best
    return img[:, y:y + size, x:x + size]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="docs/figures/moa_examples.png")
    p.add_argument("--crop", type=int, default=448, help="crop size in pixels")
    p.add_argument("--cols", type=int, default=7)
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = pd.read_csv(args.index)
    # the highest dose of each MoA shows the clearest effect; DMSO first as reference
    picks = [index[index["is_control"]].iloc[0]]
    for moa, part in sorted(index[~index["is_control"]].groupby("moa")):
        picks.append(part.sort_values("concentration").iloc[-1])

    grey = "#8b949e"  # readable on both GitHub themes
    cols = args.cols
    rows = -(-len(picks) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.75))
    for ax, r in zip(axes.flat, picks):
        img = normalize(load_field(image_paths(r, args.root)))
        ax.imshow(to_rgb(best_crop(img, args.crop)))
        ax.set_title(r["moa"], fontsize=8, color=grey, fontweight="bold", pad=4)
        ax.text(0.5, -0.04, f"{r['compound']} {r['concentration']:g} µM", transform=ax.transAxes,
                ha="center", va="top", fontsize=7.5, color=grey)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout(h_pad=2.2, w_pad=0.5)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110, transparent=True, bbox_inches="tight", pad_inches=0.05)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
