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


def run_protocols(index: pd.DataFrame, X: np.ndarray, normalization: str,
                  tvn_components: int | None = None) -> list[ev.Result]:
    if normalization == "tvn" and tvn_components:
        Xn = tvn(index, standardize_to_controls(index, X, by="plate"), eps=1e-3, n_components=tvn_components)
    else:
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
    results = run_protocols(index, X, args.normalization, args.tvn_components)
    text = ev.report(results, per_moa=args.per_moa)
    print(text)
    if args.out:
        Path(args.out).write_text(f"normalization: {args.normalization}\n\n{text}\n")


def _classic_one(args):
    paths, bounds = args
    from .classic import field_features
    from .images import load_field, normalize

    return field_features(normalize(load_field(paths), bounds=bounds))


def _percentiles_one(paths):
    from .images import channel_percentiles, load_field

    return channel_percentiles(load_field(paths))


def plate_bounds(index: pd.DataFrame, paths: list, pool) -> dict:
    """Clipping bounds per plate from its DMSO fields (median of their percentiles).

    A plate without control fields gets the median over all other plates.
    """
    ctrl = np.flatnonzero(index["is_control"].to_numpy())
    if len(ctrl) == 0:
        sys.exit("--intensity plate needs DMSO control fields in the index; use --intensity field")
    pct = list(pool.map(_percentiles_one, [paths[i] for i in ctrl], chunksize=4))
    plates = index["plate"].to_numpy()
    by_plate: dict = {}
    for i, p in zip(ctrl, pct):
        by_plate.setdefault(plates[i], []).append(p)
    bounds = {k: np.median(np.stack(v), axis=0) for k, v in by_plate.items()}
    fallback = np.median(np.stack(list(bounds.values())), axis=0)
    missing = sorted(set(plates) - set(bounds))
    if missing:
        print(f"{len(missing)} plates without controls use the median bounds of the others: {missing}")
    return {p: bounds.get(p, fallback) for p in set(plates)}


def _load_normalized(job):
    paths, bounds = job
    from .images import load_field, normalize

    return normalize(load_field(paths), bounds=bounds)


def _deep_features(jobs: list, args) -> tuple[np.ndarray, list[str]]:
    """Embed every field with a pretrained CNN; fields are loaded in background threads."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from .features import PretrainedExtractor, field_embedding

    ext = PretrainedExtractor(args.method, weights=args.weights, batch_size=args.batch_size)
    print(f"{args.method} on {ext.device}, {ext.num_features} features per tile")
    X = np.empty((len(jobs), ext.num_features), np.float32)
    n_tiles, start = 0, time.time()
    with ThreadPoolExecutor(2) as loader:
        # Executor.map would submit every job at once and keep all loaded fields
        # (about 16 MB each) in memory; keep only a few fields in flight instead.
        ahead = 4
        pending = [loader.submit(_load_normalized, j) for j in jobs[:ahead]]
        for i in range(len(jobs)):
            img = pending.pop(0).result()
            if i + ahead < len(jobs):
                pending.append(loader.submit(_load_normalized, jobs[i + ahead]))
            X[i], k = field_embedding(img, ext, size=args.tile_size)
            n_tiles += k
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                rate = (time.time() - start) / (i + 1)
                print(f"  {i + 1}/{len(jobs)} fields, {n_tiles / (i + 1):.1f} tiles per field, "
                      f"{rate:.2f} s per field, about {rate * (len(jobs) - i - 1) / 60:.0f} min left", flush=True)
    return X, [f"{args.method}_{j}" for j in range(X.shape[1])]


def cmd_features(args) -> None:
    """Extract one feature row per index row and save them as .npy (+ column names)."""
    from concurrent.futures import ProcessPoolExecutor

    from .metadata import image_paths

    index = pd.read_csv(args.index)
    paths = [image_paths(r, args.root) for _, r in index.iterrows()]
    missing = [p for ps in paths for p in ps if not p.exists()]
    if missing:
        sys.exit(f"{len(missing)} image files missing, e.g. {missing[0]}")
    with ProcessPoolExecutor(args.workers) as pool:
        if args.intensity == "plate":
            bounds = plate_bounds(index, paths, pool)
            jobs = [(ps, bounds[plate]) for ps, plate in zip(paths, index["plate"])]
        else:
            jobs = [(ps, None) for ps in paths]
        if args.method == "classic":
            rows = list(pool.map(_classic_one, jobs, chunksize=8))
    if args.method == "classic":
        names = list(rows[0])
        X = np.array([[r[n] for n in names] for r in rows], dtype=np.float32)
    else:
        X, names = _deep_features(jobs, args)
    np.save(args.out, X)
    Path(args.out).with_suffix(".columns.txt").write_text("\n".join(names) + "\n")
    print(f"{X.shape[0]} fields x {X.shape[1]} features ({args.intensity} intensity bounds) -> {args.out}")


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

    f = sub.add_parser("features", help="extract per-field features for an index")
    f.add_argument("--index", required=True)
    f.add_argument("--root", required=True, help="folder that holds the WeekN/ image folders")
    f.add_argument("--method", default="classic",
                   help="'classic' (hand-made features) or a timm model name, e.g. resnet50")
    f.add_argument("--weights", help="local checkpoint for the timm model, instead of downloading it")
    f.add_argument("--tile-size", type=int, default=224)
    f.add_argument("--batch-size", type=int, default=32)
    f.add_argument("--intensity", choices=["plate", "field"], default="plate",
                   help="clipping bounds from the plate's DMSO fields (default) or from each field itself")
    f.add_argument("--out", required=True, help="output .npy")
    f.add_argument("--workers", type=int, default=4)
    f.set_defaults(func=cmd_features)

    e = sub.add_parser("evaluate", help="NN MoA accuracy (leaky / NSC / NSCB) for a feature matrix")
    e.add_argument("--index", required=True)
    e.add_argument("--features", required=True, help=".npy with one row per index row")
    e.add_argument("--normalization", choices=sorted(NORMALIZERS), default="controls")
    e.add_argument("--tvn-components", type=int, help="with --normalization tvn: keep the top k control PCs")
    e.add_argument("--per-moa", action="store_true", help="also print accuracy per MoA")
    e.add_argument("--out")
    e.set_defaults(func=cmd_evaluate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
