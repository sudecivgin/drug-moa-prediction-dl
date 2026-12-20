# Roadmap

Each phase ends with something that can be shown: a number in the results table, a figure,
or a demo. Phases 0-2 are the minimum for a credible project; 3-6 make it stand out.

## Phase 0: Data in hand
- [x] Download the metadata (`scripts/download_bbbc021.py --metadata-only`).
- [x] Check file names and CSV columns against the dataset page (see `docs/dataset.md`).
      If `cellmoa index` raises `SchemaError`, fix the column map in `metadata.py`.
- [x] Build the index; record in `docs/dataset.md`: number of images, labelled
      compound-doses, MoA classes, compounds per class, batches.
- [x] Download a subset (1 field per well), open a few fields, save a figure with the three channels
      side by side for one compound per MoA (`docs/figures/`).

## Phase 1: Classical baseline (no deep learning)
- [x] Simple hand-made features per field: channel intensity statistics, texture,
      nuclei count (threshold on DAPI).
- [x] `cellmoa evaluate` under Leaky / NSC / NSCB, with and without control normalisation.
- [x] First row in the results table.

## Phase 2: Pretrained CNN features (transfer learning)
- [x] Tile each field (`images.informative_tiles`), embed with an ImageNet ResNet-50
      (`features.PretrainedExtractor`), average tiles per field.
- [x] Evaluate as above. Compare to phase 1.
- [x] Ablation: no normalisation / control z-score / TVN; random-weight ResNet-50 control.
- [x] All four fields per well and all DMSO fields (`--sites-per-well 4 --controls-per-plate 24`).
- [ ] Each stain embedded on its own (grey image repeated to 3 channels), embeddings
      concatenated, as in Ando et al. 2017.
- [ ] Crops centred on nuclei (from the DAPI threshold in `classic._nuclei`) instead of a
      grid of tiles.

## Phase 3: Fine-tuning
- [ ] Train a classifier on MoA labels **inside leave-one-compound-out folds**
      (`splits.leave_one_compound_out`): the held-out compound must never be in training.
- [ ] Use the trained network's penultimate layer as features; evaluate with NSC / NSCB.
- [ ] Augmentation suited to microscopy: flips, 90° rotations, small intensity jitter.
      No colour jitter that mixes channels.

## Phase 4: Self-supervised pretraining
- [ ] Pretrain on unlabelled tiles (all compounds, no MoA labels) with a DINO-style method
      or a simpler SimCLR baseline.
- [ ] Compare against ImageNet weights under NSCB. This is the most "research" result.

## Phase 5: Explainability
- [ ] Grad-CAM on correct and wrong predictions: does the model look at the cell structures
      that the MoA should change (e.g. microtubules for tubulin drugs)?
- [ ] UMAP/t-SNE of treatment profiles coloured by MoA and by batch, before and after correction.

## Phase 6: Demo and write-up
- [ ] Small web demo: upload a field, get the predicted MoA, nearest known compounds and a heatmap.
- [ ] Optional, mobile angle: export the encoder to Core ML / ONNX and time it on a phone.
- [ ] Short report (4-6 pages): question, data, protocol, results table, failure cases.

## Results: full labelled set

All 4 fields per well, all 24 DMSO fields per plate: 3,848 fields (1,320 controls),
103 treatments. Same pipeline and defaults as below.

| Features | Normalisation | Leaky | NSC | NSCB |
|---|---|---|---|---|
| hand-made (39) | none | 40.8% | 31.1% | 29.7% |
| hand-made (39) | controls | 80.6% | 68.0% [56-80] | 51.5% [37-68] |
| hand-made (39) | TVN | 80.6% | 55.3% [43-68] | 36.6% [24-52] |
| ResNet-50 ImageNet | none | 95.1% | 90.3% [82-96] | 65.3% [50-80] |
| ResNet-50 ImageNet | controls | 93.2% | 88.3% [80-95] | 68.3% [52-82] |
| ResNet-50 ImageNet | TVN | 95.1% | 90.3% [82-97] | 73.3% [58-87] |

Paired differences (points):

| Comparison | NSC | NSCB |
|---|---|---|
| ResNet-50 TVN, 1-field subset → full set | +17.5 [+9.6, +27.0] | +8.9 [-5.4, +22.5] |
| full set: hand-made (controls) → ResNet-50 (TVN) | +22.3 [+11.7, +33.3] | +21.8 [+8.6, +33.3] |

Checks on the ResNet-50 NSCB gap (73% here, 95% in Ando et al. 2017):
- Not the protocol: one profile per treatment with the treatment's batch, as in the
  literature, gives 72.8% NSCB on 92 queries (here: one profile per treatment and batch).
- Not TVN: keeping 99% of the control variance (955 PCs) gives 88.3% / 73.3%, keeping all
  1,319 PCs 76.7% / 65.3%; the 95% default (631 PCs) stays. This is an ablation, the
  default was not changed after it.
- Where it fails under NSCB: microtubule destabilizers 14% (vincristine and demecolcine,
  both Week 3, go to the Eg5 inhibitor AZ138 or to anisomycin), actin disruptors 20%.
  Everything else is 57-100%.
- What Ando et al. do differently: crops centred on segmented cells instead of a grid of
  tiles, each stain embedded on its own (as a grey image) and the embeddings
  concatenated, and a network trained for image similarity (deep metric learning).
  The first two are the next things to try here.

For hand-made features, TVN is worse than the plain control normalisation on the full
set (55% vs 68% NSC): with 39 features, 95% of the control variance is 9 PCs, which
throws away directions that carry MoA signal. TVN is kept as the CNN default only.

## Results table: 1-field-per-well subset

One field per well, 4 DMSO fields per plate (852 fields), 103 treatments, 12 MoA classes (chance ≈ 8%).
Intensity bounds from each plate's DMSO fields. "controls": centred on the plate's DMSO
fields, scaled by the pooled control standard deviation. "TVN": controls, then whitening
with the control PCs that explain 95% of the control variance.
Brackets: 95% bootstrap interval over compounds.

| Features | Normalisation | Leaky | NSC | NSCB |
|---|---|---|---|---|
| hand-made (39) | none | 36.9% | 20.4% | 18.8% |
| hand-made (39) | controls | 72.8% | 53.4% [37-69] | 37.6% [24-52] |
| hand-made (39) | TVN | 72.8% | 55.3% [41-69] | 37.6% [23-53] |
| ResNet-50 random weights | none | 60.2% | 47.6% | 35.6% |
| ResNet-50 random weights | TVN | 71.8% | 50.5% [37-63] | 33.7% [19-48] |
| ResNet-50 ImageNet | none | 85.4% | 73.8% [63-83] | 64.4% [50-78] |
| ResNet-50 ImageNet | controls | 82.5% | 69.9% [58-80] | 50.5% [35-66] |
| ResNet-50 ImageNet | TVN | 78.6% | 72.8% [61-82] | 64.4% [51-76] |
| fine-tuned | TVN | | | |
| self-supervised | TVN | | | |

Paired differences (bootstrap over compounds, NSC / NSCB, points):

| Comparison | NSC | NSCB |
|---|---|---|
| hand-made → ResNet-50 ImageNet (TVN) | +17.5 [+3.1, +32.3] | +26.7 [+10.9, +42.5] |
| ResNet-50 random → ImageNet (TVN) | +22.3 [+8.8, +35.9] | +30.7 [+15.5, +46.9] |
| hand-made controls, per-plate sd → pooled sd | +15.5 [+0.0, +31.8] | +5.9 [-2.1, +14.4] |
| ResNet-50 ImageNet, none → TVN | -1.0 [-11.6, +9.7] | +0.0 [-13.9, +13.0] |

### History of the normalisation
- v0.2 clipped each field with its own percentiles and z-scored against each plate's own
  controls: hand-made NSC 30.1%, NSCB 27.7%.
- Plate-DMSO clipping bounds: NSC 37.9%, NSCB 31.7% (not significant on its own).
- Scaling by each plate's control sd broke on CNN features: with 4 controls per plate,
  some of the 2048 sds are near zero and values reached 65,000 (NSC 7.8%, chance level).
  Scaling by the pooled control sd fixes it, and also helps the hand-made features
  (NSC 37.9% → 53.4%). Old behaviour: `standardize_to_controls(..., scale="group")`.
- TVN whitening every direction amplified directions where controls barely vary; with
  2048 features it is also rank-deficient. TVN now keeps the PCs explaining 95% of the
  control variance (9 of 39 hand-made, 132 of 2048 CNN features). The 95% rule was set
  before comparing; a sweep over k (32: 70.9%, 64: 75.7%, 128: 73.8%, 200: 45.6% NSC)
  shows the result is not sensitive to it unless nearly every direction is kept.

### Open points
- Normalisation does not help ImageNet features on this subset (none vs TVN: no
  difference). On the full set, with 24 controls per plate, TVN adds 8 points NSCB
  over no normalisation (65.3% → 73.3%).
- Weak MoAs with ResNet-50 under NSC: DNA damage 22%, protein degradation 29%, actin
  disruptors 40%. Fine-tuning (phase 3) should target these.
- With plate bounds, the 99th percentile of tubulin reaches the upper clip in 403 of 852
  fields (actin: 272). A higher upper bound may keep more signal.
- Superseded by the full-set results above: with all fields and controls, ResNet-50
  reaches 90% NSC.
