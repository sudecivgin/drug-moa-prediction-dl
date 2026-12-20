# BBBC021 dataset notes

Dataset page: https://bbbc.broadinstitute.org/BBBC021

## What it is
- MCF-7 breast cancer cells treated with a panel of small molecules at several concentrations,
  plus DMSO (solvent-only) controls.
- Three fluorescent stains per field: **DAPI** (DNA, nucleus), **tubulin** and **actin**
  (cytoskeleton). One greyscale TIFF per stain.
- Imaged in weekly batches; plates are grouped by week in the folder names.
- 13,200 fields of view (each one TIFF per stain) on 55 plates, 113 compounds.
- 103 compound-concentrations of 38 compounds carry one of 12 MoA labels; the MoA file also
  lists DMSO, which we treat as the control, not as a class.

## Checked on the first download (2026-12-13)
All assumptions held. Inside each plate archive the files sit under `<WeekN_plate>/`, so the
download script extracts them under `<WeekN>/` to match the paths in the image CSV.

| Assumption | Where | Confirmed? |
|---|---|---|
| Metadata files `BBBC021_v1_image.csv`, `BBBC021_v1_compound.csv`, `BBBC021_v1_moa.csv` under `https://data.broadinstitute.org/bbbc/BBBC021/` | `scripts/download_bbbc021.py` | yes |
| Image CSV columns `Image_FileName_{DAPI,Tubulin,Actin}`, `Image_PathName_{...}`, `Image_Metadata_Plate_DAPI`, `Image_Metadata_Well_DAPI`, `Replicate`, `Image_Metadata_Compound`, `Image_Metadata_Concentration` | `metadata.IMAGE_COLUMNS` | yes |
| MoA CSV columns `compound`, `concentration`, `moa` | `metadata.MOA_COLUMNS` | yes |
| One zip per plate folder, named `BBBC021_v1_images_<folder>.zip` | `download_bbbc021.plate_archives` | yes |
| Batch (week) can be read from the folder name (`Week1/...`) | `metadata.batch_from_path` | yes |

## Numbers from `cellmoa index`
| | value |
|---|---|
| fields in index (labelled + DMSO) | 3,848 |
| DMSO control fields | 1,320 |
| labelled fields | 2,528 (4 sites per well) |
| labelled compound-concentrations | 103 |
| MoA classes | 12 |
| batches (weeks) | 10 |
| plate archives | 55, about 830 MB each, about 45 GB in total |

## Per MoA
| MoA | compounds | treatments | fields | weeks |
|---|---|---|---|---|
| DNA damage | 4 | 9 | 108 | 2 |
| Protein degradation | 4 | 7 | 84 | 3 |
| Microtubule destabilizers | 4 | 14 | 168 | 2 |
| DNA replication | 4 | 8 | 96 | 3 |
| Microtubule stabilizers | 3 | 9 | 1,428 | 10 |
| Aurora kinase inhibitors | 3 | 12 | 144 | 3 |
| Actin disruptors | 3 | 5 | 60 | 2 |
| Epithelial | 3 | 8 | 88 | 3 |
| Protein synthesis | 3 | 8 | 96 | 2 |
| Kinase inhibitors | 3 | 5 | 40 | 1 |
| Cholesterol-lowering | 2 | 6 | 72 | 1 |
| Eg5 inhibitors | 2 | 12 | 144 | 2 |

Two things follow for evaluation:
- **Kinase inhibitors** and **Cholesterol-lowering** were imaged in a single week, so under
  NSCB they have no valid reference and are skipped.
- **Microtubule stabilizers** has many more fields: taxol is imaged on every plate as a
  positive control. Treatment-level profiles (median per compound-dose) keep it from
  dominating.

## Subsets used
`scripts/download_bbbc021.py --subset` with:

| Options | Fields | Labelled | DMSO | Size |
|---|---|---|---|---|
| default (1 site per well, 4 DMSO fields per plate) | 852 | 632 | 220 | about 3 GB |
| `--sites-per-well 4 --controls-per-plate 24` (everything labelled) | 3,848 | 2,528 | 1,320 | about 29 GB |

The first was used for the early experiments, the second for the current results.
