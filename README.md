# Cell image MoA prediction: deep learning for phenotypic drug discovery

Can a neural network tell **what a drug does to a cell** just by looking at a microscope image?

This project predicts a compound's **mechanism of action (MoA)**, for example "breaks DNA" or
"stabilises microtubules", from fluorescence microscopy images of treated cancer cells, using the
public **BBBC021** benchmark. Pharmaceutical companies use the same idea (image-based
profiling) to guess what an unknown molecule does before running costly assays.

The focus is on **measuring honestly**. On this dataset a model can look accurate by
recognising the *compound* or the *imaging week* instead of the *mechanism*. Every result
here is reported under three protocols, side by side:

| Protocol | Query is matched against | What it measures |
|---|---|---|
| Leaky | everything else, including other doses of the same compound | an upper bound, inflated |
| **NSC** | other compounds only | generalisation to unseen compounds |
| **NSCB** | other compounds from other batches | the above, with batch effects removed as a shortcut |

> **Status: skeleton (v0.1).** Data loading, leakage-free splits, batch correction and
> the evaluation protocol are implemented and tested on synthetic data. Nothing has been
> run on real BBBC021 images yet; see [docs/plan.md](docs/plan.md) for the roadmap.

## Approach

```
3-channel images ─► normalise & tile ─► encoder ─► per-image features
(DNA, tubulin,                          (pretrained CNN │
 actin)                                  → fine-tuned   │
                                         → self-supervised)
                                                        ▼
                     batch correction on DMSO controls (z-score / TVN)
                                                        ▼
                     treatment profiles (median per compound-dose)
                                                        ▼
                     1-nearest-neighbour MoA ─► accuracy under Leaky / NSC / NSCB
                                                        ▼
                     Grad-CAM: which part of the cell drove the prediction
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q            # 20 tests, no data needed
cellmoa demo         # the evaluation protocol on synthetic features
```

`cellmoa demo` shows the core point of the project with synthetic features that contain a
real MoA signal plus compound and batch shortcuts:

| normalization | Leaky | NSC | NSCB |
|---|---|---|---|
| none | 100.0% | 77.8% | 34.7% |
| DMSO-control z-score | 100.0% | 83.3% | 79.2% |

These numbers come from synthetic data and say nothing about BBBC021 itself.

### With the real data (next step)

```bash
python scripts/download_bbbc021.py --metadata-only
cellmoa index --images data/raw/BBBC021_v1_image.csv --moa data/raw/BBBC021_v1_moa.csv
python scripts/download_bbbc021.py --plates 2        # a first small slice of images
pip install -e ".[dl]"                               # torch, torchvision, timm
```

## Repository layout

| Path | Contents |
|---|---|
| `src/cellmoa/metadata.py` | reads the BBBC021 CSVs, checks their columns, builds the image index |
| `src/cellmoa/splits.py` | random (leaky), leave-one-compound-out (NSC) and NSCB splits, leakage check |
| `src/cellmoa/images.py` | loads 3-channel fields, percentile normalisation, tiling, empty-tile filter |
| `src/cellmoa/features.py` | pretrained backbone feature extractor (timm) |
| `src/cellmoa/profiles.py` | DMSO-control standardisation, TVN, treatment profiles |
| `src/cellmoa/evaluate.py` | nearest-neighbour MoA accuracy under Leaky / NSC / NSCB |
| `src/cellmoa/synthetic.py` | synthetic features for tests and the demo |
| `scripts/download_bbbc021.py` | downloads metadata and image archives |
| `docs/` | roadmap, evaluation protocol, dataset notes, biology primer |

## Data and credit

BBBC021 is from the Broad Bioimage Benchmark Collection. Please cite the dataset as its
page asks:

- Caie P. D. et al. *High-content phenotypic profiling of drug response signatures across distinct cancer cells.* Molecular Cancer Therapeutics, 2010.
- Ljosa V., Sokolnicki K. L., Carpenter A. E. *Annotated high-throughput microscopy image sets for validation.* Nature Methods, 2012.

The images are not stored in this repository.

## License

MIT, for the code. The dataset has its own terms; see its page.
