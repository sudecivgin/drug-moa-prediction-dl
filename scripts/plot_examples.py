"""Figure: one example field per MoA, channels merged (DAPI blue, tubulin green, actin red).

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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="docs/figures/moa_examples.png")
    p.add_argument("--crop", type=int, default=512, help="centre crop size in pixels")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = pd.read_csv(args.index)
    # the highest dose of each MoA shows the clearest effect; DMSO first as reference
    picks = [index[index["is_control"]].iloc[0]]
    for moa, part in sorted(index[~index["is_control"]].groupby("moa")):
        picks.append(part.sort_values("concentration").iloc[-1])

    cols = 4
    rows = -(-len(picks) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
    for ax, r in zip(axes.flat, picks):
        img = normalize(load_field(image_paths(r, args.root)))
        h, w = img.shape[1:]
        y, x = (h - args.crop) // 2, (w - args.crop) // 2
        ax.imshow(to_rgb(img[:, y:y + args.crop, x:x + args.crop]))
        ax.set_title(f"{r['moa']}\n{r['compound']} {r['concentration']:g} µM", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("BBBC021: one field per mechanism of action (blue DNA, green tubulin, red actin)", fontsize=11)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
