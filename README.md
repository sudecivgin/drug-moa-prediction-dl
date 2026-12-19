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

> **Status (v0.3): pretrained CNN features done.** ImageNet ResNet-50 features reach 73% NSC
> and 64% NSCB on a first subset (one field per well), against 55% / 38% for hand-made
> features. Fine-tuning is next; see [docs/plan.md](docs/plan.md).

![One field per mechanism of action](docs/figures/moa_examples.png)

<sub>One field per mechanism of action at its highest dose, DMSO = untreated. Blue: DNA, green: tubulin, red: actin.</sub>

## Results

One field per well, 103 labelled treatments, 12 MoA classes (chance ≈ 8%). Intensities are
clipped with bounds from each plate's DMSO fields, features are centred on each plate's
DMSO fields and scaled by the pooled control spread, then whitened with TVN (95% of the
control variance). Brackets: 95% bootstrap interval over compounds.

| Features | Leaky | NSC | NSCB |
|---|---|---|---|
| hand-made (39) | 72.8% | 55.3% [41-69] | 37.6% [23-53] |
| ResNet-50, random weights (2048) | 71.8% | 50.5% [37-63] | 33.7% [19-48] |
| **ResNet-50, ImageNet (2048)** | 78.6% | **72.8%** [61-82] | **64.4%** [51-76] |

- **ImageNet features beat hand-made ones**: +17.5 points NSC [+3, +32] and +26.7 NSCB
  [+11, +43], paired bootstrap over compounds.
- **It is the pretraining, not the architecture**: the same network with random weights is
  22 points (NSC) and 31 points (NSCB) worse.
- **The leaky number misleads**: hand-made features look nearly as good as ResNet-50 under
  Leaky (73% vs 79%), the difference only shows when the compound must be unseen.
- Still weak: DNA damage (22% NSC), protein degradation (29%), actin disruptors (40%).

With about 100 queries from 38 compounds the intervals are wide; compare two feature sets
with `evaluate.paired_difference`, which resamples the same compounds for both. Full table,
ablations and history in [docs/plan.md](docs/plan.md).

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
pytest -q            # 35 tests, no data needed
cellmoa demo         # the evaluation protocol on synthetic features
```

`cellmoa demo` shows the core point of the project with synthetic features that contain a
real MoA signal plus compound and batch shortcuts:

| normalization | Leaky | NSC | NSCB |
|---|---|---|---|
| none | 100.0% | 77.8% | 34.7% |
| DMSO-control normalisation | 100.0% | 83.3% | 84.7% |

These numbers come from synthetic data and say nothing about BBBC021 itself.

### With the real data

```bash
python scripts/download_bbbc021.py --subset          # labelled fields, 1 per well (~3 GB)
cellmoa features --index data/raw/index_subset.csv --root data/raw --out data/classic.npy
cellmoa evaluate --index data/raw/index_subset.csv --features data/classic.npy --normalization tvn --per-moa
pip install -e ".[viz]" && python scripts/plot_examples.py --index data/raw/index_subset.csv --root data/raw
```

ResNet-50 features (`pip install -e ".[dl]"`; about 15 minutes on 4 CPU cores):

```bash
cellmoa features --index data/raw/index_subset.csv --root data/raw --method resnet50 --out data/resnet50.npy
cellmoa evaluate --index data/raw/index_subset.csv --features data/resnet50.npy --normalization tvn --per-moa
```

timm downloads the weights from the Hugging Face hub. Where that is blocked, take the same
weights (`resnet50.a1_in1k`) from the pytorch-image-models GitHub releases and convert them
once; the script checks the file's hash before loading it:

```bash
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth
python scripts/convert_checkpoint.py resnet50_a1_0-14fe96d1.pth
cellmoa features ... --method resnet50 --weights resnet50_a1_0-14fe96d1.safetensors
```

`--subset` reads only the needed TIFFs out of the remote plate archives with HTTP range
requests instead of downloading all 45 GB.

## Data and credit

BBBC021 is from the Broad Bioimage Benchmark Collection. Please cite the dataset as its
page asks:

- Caie P. D. et al. *High-content phenotypic profiling of drug response signatures across distinct cancer cells.* Molecular Cancer Therapeutics, 2010.
- Ljosa V., Sokolnicki K. L., Carpenter A. E. *Annotated high-throughput microscopy image sets for validation.* Nature Methods, 2012.

The images are not stored in this repository.

## License

MIT, for the code. The dataset has its own terms; see its page.
