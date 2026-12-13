# BBBC021 dataset notes

Dataset page: https://bbbc.broadinstitute.org/BBBC021

## What it is (from the literature; confirm on the page)
- MCF-7 breast cancer cells treated with a panel of small molecules at several concentrations,
  plus DMSO (solvent-only) controls.
- Three fluorescent stains per field: **DAPI** (DNA, nucleus), **tubulin** and **actin**
  (cytoskeleton). One greyscale TIFF per stain.
- Imaged in weekly batches; plates are grouped by week in the folder names.
- A subset of compound-concentrations carries a MoA label (around a dozen classes).

## To check on the first download
The code assumes the following. If any is wrong, adjust `metadata.py` or the download script.

| Assumption | Where | Confirmed? |
|---|---|---|
| Metadata files `BBBC021_v1_image.csv`, `BBBC021_v1_compound.csv`, `BBBC021_v1_moa.csv` under `https://data.broadinstitute.org/bbbc/BBBC021/` | `scripts/download_bbbc021.py` | [ ] |
| Image CSV columns `Image_FileName_{DAPI,Tubulin,Actin}`, `Image_PathName_{...}`, `Image_Metadata_Plate_DAPI`, `Image_Metadata_Well_DAPI`, `Replicate`, `Image_Metadata_Compound`, `Image_Metadata_Concentration` | `metadata.IMAGE_COLUMNS` | [ ] |
| MoA CSV columns `compound`, `concentration`, `moa` | `metadata.MOA_COLUMNS` | [ ] |
| One zip per plate folder, named `BBBC021_v1_images_<folder>.zip` | `download_bbbc021.plate_archives` | [ ] |
| Batch (week) can be read from the folder name (`Week1/...`) | `metadata.batch_from_path` | [ ] |

## Fill in after `cellmoa index`
| | value |
|---|---|
| images in index | |
| DMSO control images | |
| labelled compound-concentrations | |
| MoA classes | |
| batches | |
| total size on disk | |
