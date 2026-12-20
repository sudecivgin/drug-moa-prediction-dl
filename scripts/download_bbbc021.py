"""Download BBBC021: metadata, a subset of fields, or whole plate archives.

    python scripts/download_bbbc021.py --metadata-only
    python scripts/download_bbbc021.py --subset                    # labelled fields, 1 site per well (~3 GB)
    python scripts/download_bbbc021.py --subset --sites-per-well 4 --controls-per-plate 24
                                    # every labelled field and every DMSO field (~15 GB)
    python scripts/download_bbbc021.py --plates 2                  # first 2 whole plate archives
    python scripts/download_bbbc021.py --all                       # everything (~45 GB)

``--subset`` reads single TIFFs out of the remote plate archives with HTTP range
requests (see ``cellmoa.remotezip``), so only the selected fields are transferred.
It also writes ``index_subset.csv``, the image index restricted to what was downloaded.
Files that already exist are skipped, so the script can be re-run after an interruption.
Images land in ``<out>/<WeekN>/<WeekN_plate>/<file>.tif``, matching the image CSV paths.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from cellmoa.metadata import CHANNELS, build_index, load_image_table, load_moa_table
from cellmoa.remotezip import RangeFile, http_fetcher

BASE_URL = "https://data.broadinstitute.org/bbbc/BBBC021/"
METADATA = ["BBBC021_v1_image.csv", "BBBC021_v1_compound.csv", "BBBC021_v1_moa.csv"]


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip   {dest.name}")
        return
    print(f"fetch  {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def archive_name(plate_dir: str) -> str:
    """'Week1/Week1_22123' -> 'BBBC021_v1_images_Week1_22123.zip'."""
    return f"BBBC021_v1_images_{Path(plate_dir).name}.zip"


def select_subset(index: pd.DataFrame, sites_per_well: int, controls_per_plate: int) -> pd.DataFrame:
    """Labelled fields with site <= sites_per_well, plus up to controls_per_plate DMSO fields
    per plate, also with site <= sites_per_well (each plate has 24 DMSO fields over 6 wells)."""
    site = index["file_DAPI"].str.extract(r"_s(\d+)_", expand=False).astype(int)
    labelled = index[~index["is_control"] & (site <= sites_per_well)]
    ctrl = index[index["is_control"] & (site <= sites_per_well)].sort_values(["plate", "well", "file_DAPI"])
    ctrl = ctrl.groupby("plate").head(controls_per_plate)
    return pd.concat([labelled, ctrl]).sort_index()


def download_plate(base_url: str, plate_dir: str, rows: pd.DataFrame, out: Path) -> tuple[str, int, int]:
    """Extract the selected channel files of one plate; returns (plate, written, skipped)."""
    wanted = []
    for _, r in rows.iterrows():
        for c in CHANNELS:
            dest = out / r[f"dir_{c}"] / r[f"file_{c}"]
            if not (dest.exists() and dest.stat().st_size > 0):
                wanted.append((f"{Path(r[f'dir_{c}']).name}/{r[f'file_{c}']}", dest))
    if not wanted:
        return plate_dir, 0, len(rows) * len(CHANNELS)
    fetcher, size = http_fetcher(base_url + archive_name(plate_dir))
    with zipfile.ZipFile(RangeFile(fetcher, size)) as z:
        offsets = {i.filename: i.header_offset for i in z.infolist()}
        for member, dest in sorted(wanted, key=lambda w: offsets.get(w[0], 0)):  # sequential reads
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(z.read(member))
            tmp.rename(dest)
    return plate_dir, len(wanted), len(rows) * len(CHANNELS) - len(wanted)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw", type=Path)
    p.add_argument("--base-url", default=BASE_URL)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--metadata-only", action="store_true")
    g.add_argument("--subset", action="store_true", help="only labelled fields and a few controls")
    g.add_argument("--plates", type=int, help="download only the first N whole plate archives")
    g.add_argument("--all", action="store_true")
    p.add_argument("--sites-per-well", type=int, default=1, help="with --subset: 1-4 fields per well")
    p.add_argument("--controls-per-plate", type=int, default=4, help="with --subset: DMSO fields per plate")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-extract", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name in METADATA:
        fetch(args.base_url + name, args.out / name)
    if args.metadata_only or not (args.subset or args.plates or args.all):
        print("metadata done.")
        return

    images = load_image_table(args.out / METADATA[0])

    if args.subset:
        index = build_index(images, load_moa_table(args.out / METADATA[2]))
        subset = select_subset(index, args.sites_per_well, args.controls_per_plate)
        subset.to_csv(args.out / "index_subset.csv", index=False)
        print(f"{len(subset)} fields ({int(subset['is_control'].sum())} controls) on {subset['dir_DAPI'].nunique()} plates")
        failed = 0
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(download_plate, args.base_url, d, rows, args.out)
                    for d, rows in subset.groupby("dir_DAPI")]
            for i, job in enumerate(as_completed(jobs), 1):
                try:
                    plate, written, skipped = job.result()
                    print(f"[{i}/{len(jobs)}] {plate}: {written} written, {skipped} already there", flush=True)
                except Exception as exc:
                    failed += 1
                    print(f"[{i}/{len(jobs)}] FAILED: {exc}", file=sys.stderr, flush=True)
        print(f"done. index: {args.out / 'index_subset.csv'}" + (f"; {failed} plates failed, re-run to retry" if failed else ""))
        return

    archives = [archive_name(d) for d in images["dir_DAPI"].drop_duplicates()]
    if args.plates:
        archives = archives[: args.plates]
    for name in archives:
        dest = args.out / name
        try:
            fetch(args.base_url + name, dest)
        except Exception as exc:  # keep going; report at the end
            print(f"FAILED {name}: {exc}", file=sys.stderr)
            continue
        if not args.no_extract:
            week = name.removeprefix("BBBC021_v1_images_").split("_")[0]
            with zipfile.ZipFile(dest) as z:
                z.extractall(args.out / week)


if __name__ == "__main__":
    main()
