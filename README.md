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

> **Status (v0.4): pretrained CNN features on the full labelled set.** ImageNet ResNet-50
> features reach 90% NSC and 73% NSCB on all 3,848 labelled and DMSO fields, against 68% / 52%
> for hand-made features. NSC is at the level of published ImageNet-feature results; NSCB
> is still about 20 points behind the best reported. Next: crops centred on cells and one
> embedding per stain (as in the best published method), then fine-tuning.
> See [docs/plan.md](docs/plan.md).

![One field per mechanism of action](docs/figures/moa_examples.png)

<sub>One field per mechanism of action at its highest dose, DMSO = untreated. Blue: DNA, green: tubulin, red: actin.</sub>

## Results

All 4 fields per well, all 24 DMSO fields per plate (3,848 fields), 103 labelled treatments,
12 MoA classes (chance ≈ 8%). Intensities clipped with bounds from each plate's DMSO
fields, features centred on each plate's DMSO fields and scaled by the pooled control
spread, then (CNN) whitened with TVN keeping 95% of the control variance.
Brackets: 95% bootstrap interval over compounds.

| Features | Normalisation | Leaky | NSC | NSCB |
|---|---|---|---|---|
| hand-made (39) | controls | 80.6% | 68.0% [56-80] | 51.5% [37-68] |
| **ResNet-50, ImageNet (2048)** | TVN | 95.1% | **90.3%** [82-97] | **73.3%** [58-87] |
| *published, for reference* | | | | |
| Ando et al. 2017, deep metric network + TVN | | | 96% | 95% |

- **ImageNet features beat hand-made ones** by about 22 points under both NSC and NSCB
  (paired bootstrap, both intervals above zero). On a 1-field-per-well subset, the same
  network with random weights is 22-31 points worse than with ImageNet weights: the gain
  comes from pretraining, not from the architecture.
- **More data mattered as much as the model**: going from 1 to 4 fields per well and
  from 4 to 24 controls per plate added 17.5 points NSC to ResNet-50 [+10, +27].
- **The NSCB gap is mostly microtubule destabilizers** (2 of 14 right). Without same-week
  references, vincristine and demecolcine are matched to the Eg5 inhibitor AZ138: both
  classes arrest cells in mitosis, so they look alike, and the right partner was only in
  the same week. The gap is not a protocol difference: one profile per treatment, as in
  the literature, gives the same NSCB (72.8%).
- **The leaky number misleads**: hand-made features look 81% accurate under Leaky.

With about 100 queries from 38 compounds the intervals are wide; compare two feature sets
with `evaluate.paired_difference`, which resamples the same compounds for both. Full
tables, ablations and history in [docs/plan.md](docs/plan.md).

## Approach

```
3 stains per field (DNA, tubulin, actin)
        │  clip with intensity bounds from the plate's DMSO fields
        ▼
field features, one of:
   ✓ hand-made (39): intensity, texture, nuclei, channel correlation, on the whole field
   ✓ ImageNet ResNet-50 (2048): mean over the 224 px tiles that contain cells
   … fine-tuned, self-supervised
        ▼
correction on DMSO controls: centre per plate, pooled scale (+ TVN for CNN features)
        ▼
treatment profiles (median per compound-dose)
        ▼
1-nearest-neighbour MoA ─► accuracy under Leaky / NSC / NSCB, with bootstrap intervals
        ▼
… Grad-CAM: which part of the cell drove the prediction
```

✓ done, … planned.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q            # 35 tests, no data needed (the 4 CNN tests skip without the [dl] extras)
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
# every labelled field and every DMSO field (~29 GB), as in the results above
python scripts/download_bbbc021.py --subset --sites-per-well 4 --controls-per-plate 24
# or a quick start: 1 field per well, 4 DMSO fields per plate (~3 GB)
python scripts/download_bbbc021.py --subset
cellmoa features --index data/raw/index_subset.csv --root data/raw --out data/classic.npy
cellmoa evaluate --index data/raw/index_subset.csv --features data/classic.npy --normalization controls --per-moa
pip install -e ".[viz]" && python scripts/plot_examples.py --index data/raw/index_subset.csv --root data/raw
```

ResNet-50 features (`pip install -e ".[dl]"`; on 4 CPU cores about 15 minutes for the 1-field subset, 35 for everything):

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
requests instead of downloading all 45 GB, and writes `data/raw/index_subset.csv` for what
it downloaded; a later run with other options overwrites that file. Normalisation:
`controls` for hand-made features, `tvn` for CNN features (see the results tables).

## Data and credit

BBBC021 is from the Broad Bioimage Benchmark Collection. Please cite the dataset as its
page asks:

- Caie P. D. et al. *High-content phenotypic profiling of drug response signatures across distinct cancer cells.* Molecular Cancer Therapeutics, 2010.
- Ljosa V., Sokolnicki K. L., Carpenter A. E. *Annotated high-throughput microscopy image sets for validation.* Nature Methods, 2012.

The images are not stored in this repository.

## License

MIT, for the code. The dataset has its own terms; see its page.
