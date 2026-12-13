"""Command line: ``cellmoa demo | index | evaluate``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as ev
from .metadata import build_index, load_image_table, load_moa_table, summarize
from .profiles import aggregate, standardize_to_controls, tvn
from .synthetic import make_dataset

NORMALIZERS = {
    "none": lambda index, X: X,
    "controls": lambda index, X: standardize_to_controls(index, X, by="plate"),
    "tvn": lambda index, X: tvn(index, standardize_to_controls(index, X, by="plate"), eps=1e-3),
}


def run_protocols(index: pd.DataFrame, X: np.ndarray, normalization: str) -> list[ev.Result]:
    Xn = NORMALIZERS[normalization](index, X)
    per_treatment = aggregate(index, Xn, by=("compound", "concentration"))
    per_batch = aggregate(index, Xn, by=("compound", "concentration", "batch"))
    return [ev.nearest_neighbor_moa(per_treatment, "leaky"),
            ev.nearest_neighbor_moa(per_treatment, "nsc"),
            ev.nearest_neighbor_moa(per_batch, "nscb")]


def cmd_demo(args) -> None:
    index, X = make_dataset(seed=args.seed)
    print("Synthetic data: the numbers illustrate the protocol, they say nothing about BBBC021.\n")
    for norm in ("none", "controls"):
        print(f"normalization = {norm}")
        print(ev.report(run_protocols(index, X, norm)), "\n")


def cmd_index(args) -> None:
    index = build_index(load_image_table(args.images), load_moa_table(args.moa))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(args.out, index=False)
    print(f"{len(index)} images ({int(index['is_control'].sum())} DMSO controls) -> {args.out}\n")
    print(summarize(index).to_markdown() if _has_tabulate() else summarize(index))


def cmd_evaluate(args) -> None:
    index = pd.read_csv(args.index)
    X = np.load(args.features)
    if len(X) != len(index):
        sys.exit(f"features have {len(X)} rows but the index has {len(index)}")
    results = run_protocols(index, X, args.normalization)
    text = ev.report(results)
    print(text)
    if args.out:
        Path(args.out).write_text(f"normalization: {args.normalization}\n\n{text}\n")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="cellmoa", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run the evaluation protocol on synthetic features")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=cmd_demo)

    i = sub.add_parser("index", help="join the BBBC021 metadata CSVs into one image index")
    i.add_argument("--images", required=True, help="BBBC021_v1_image.csv")
    i.add_argument("--moa", required=True, help="BBBC021_v1_moa.csv")
    i.add_argument("--out", default="data/index.csv")
    i.set_defaults(func=cmd_index)

    e = sub.add_parser("evaluate", help="NN MoA accuracy (leaky / NSC / NSCB) for a feature matrix")
    e.add_argument("--index", required=True)
    e.add_argument("--features", required=True, help=".npy with one row per index row")
    e.add_argument("--normalization", choices=sorted(NORMALIZERS), default="controls")
    e.add_argument("--out")
    e.set_defaults(func=cmd_evaluate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
