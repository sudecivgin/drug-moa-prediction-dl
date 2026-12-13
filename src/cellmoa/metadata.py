"""Load the BBBC021 metadata tables and join them into one image index.

BBBC021 ships three CSV files next to the images:

* an image table: one row per imaging field, with a file name and folder per channel,
  the plate, the well, the compound and its concentration;
* a compound table: compound names and SMILES;
* a MoA table: the mechanism-of-action label for each annotated compound-concentration.

Column names below follow the published files as we expect them. ``load_image_table``
checks them on load and fails with the list of columns it actually found, so a
mismatch shows up on the first run instead of as silently wrong data.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

CHANNELS = ("DAPI", "Tubulin", "Actin")
"""Stains in BBBC021: DAPI marks DNA (nucleus), tubulin and actin mark the cytoskeleton."""

CONTROL_COMPOUND = "DMSO"
"""The solvent-only control. It carries no MoA signal and is used for normalisation."""

IMAGE_COLUMNS = {
    "plate": "Image_Metadata_Plate_DAPI",
    "well": "Image_Metadata_Well_DAPI",
    "replicate": "Replicate",
    "compound": "Image_Metadata_Compound",
    "concentration": "Image_Metadata_Concentration",
    **{f"file_{c}": f"Image_FileName_{c}" for c in CHANNELS},
    **{f"dir_{c}": f"Image_PathName_{c}" for c in CHANNELS},
}
MOA_COLUMNS = {"compound": "compound", "concentration": "concentration", "moa": "moa"}

_BATCH_RE = re.compile(r"(Week\d+)", re.IGNORECASE)


class SchemaError(ValueError):
    """A metadata file does not have the columns this code expects."""


def _check_columns(df: pd.DataFrame, wanted: dict[str, str], source: str) -> None:
    missing = [col for col in wanted.values() if col not in df.columns]
    if missing:
        raise SchemaError(
            f"{source}: missing columns {missing}. Found: {list(df.columns)}. "
            "Update the column map in cellmoa/metadata.py to match the file."
        )


def load_image_table(path: str | Path) -> pd.DataFrame:
    """Read the image CSV and rename its columns to short names."""
    raw = pd.read_csv(path)
    _check_columns(raw, IMAGE_COLUMNS, str(path))
    df = raw[list(IMAGE_COLUMNS.values())].rename(columns={v: k for k, v in IMAGE_COLUMNS.items()})
    df["batch"] = df["dir_DAPI"].map(batch_from_path)
    return df


def load_moa_table(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    _check_columns(raw, MOA_COLUMNS, str(path))
    return raw[list(MOA_COLUMNS.values())].rename(columns={v: k for k, v in MOA_COLUMNS.items()})


def batch_from_path(folder: str) -> str:
    """Images were acquired in weekly batches; the week is part of the folder name."""
    match = _BATCH_RE.search(str(folder))
    return match.group(1).capitalize() if match else "unknown"


def build_index(images: pd.DataFrame, moa: pd.DataFrame, keep_controls: bool = True) -> pd.DataFrame:
    """Attach MoA labels to images.

    Keeps the images whose compound-concentration has a MoA label, plus the DMSO
    controls when ``keep_controls`` is true (they are needed for normalisation).
    Adds ``is_control`` and ``treatment`` ("compound@concentration") columns.
    """
    df = images.merge(moa, on=["compound", "concentration"], how="left")
    df["is_control"] = df["compound"].eq(CONTROL_COMPOUND)
    df.loc[df["is_control"], "moa"] = CONTROL_COMPOUND
    keep = df["moa"].notna() & (keep_controls | ~df["is_control"])
    df = df[keep].reset_index(drop=True)
    df["treatment"] = df["compound"] + "@" + df["concentration"].map(lambda c: f"{c:g}")
    return df


def image_paths(row: pd.Series, root: str | Path) -> list[Path]:
    """Paths of the three channel files of one imaging field, in CHANNELS order."""
    root = Path(root)
    return [root / str(row[f"dir_{c}"]) / str(row[f"file_{c}"]) for c in CHANNELS]


def summarize(index: pd.DataFrame) -> pd.DataFrame:
    """Counts per MoA: compounds, treatments, images and batches."""
    labelled = index[~index["is_control"]]
    return (
        labelled.groupby("moa")
        .agg(compounds=("compound", "nunique"), treatments=("treatment", "nunique"),
             images=("treatment", "size"), batches=("batch", "nunique"))
        .sort_values("compounds", ascending=False)
    )
