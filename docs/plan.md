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
- [ ] Tile each field (`images.informative_tiles`), embed with an ImageNet ResNet-50
      (`features.PretrainedExtractor`), average tiles per field.
- [ ] Evaluate as above. Compare to phase 1.
- [ ] Ablation: no normalisation / control z-score / TVN.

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

## Results table

Subset: one field per well, 103 treatments, 12 MoA classes (chance ≈ 8%).
Brackets: 95% bootstrap interval over compounds.

| Features | Intensity bounds | Normalisation | Leaky | NSC | NSCB |
|---|---|---|---|---|---|
| hand-made (39) | per field | none | 33.0% | 25.2% | 23.8% |
| hand-made (39) | per field | controls | 71.8% | 30.1% [19-43] | 27.7% [16-40] |
| hand-made (39) | per field | TVN | 81.6% | 26.2% | 22.8% |
| hand-made (39) | plate DMSO | none | 36.9% | 20.4% | 18.8% |
| hand-made (39) | plate DMSO | controls | 77.7% | 37.9% [25-52] | 31.7% [19-47] |
| hand-made (39) | plate DMSO | TVN | 81.6% | 26.2% | 20.8% |
| ResNet-50 ImageNet | plate DMSO | controls | | | |
| ResNet-50 ImageNet | plate DMSO | TVN | | | |
| fine-tuned | plate DMSO | TVN | | | |
| self-supervised | plate DMSO | TVN | | | |

Plate vs field bounds (controls, paired bootstrap over compounds): NSC +7.8 points
[-7.1, +25.0], NSCB +4.0 [-8.7, +20.2]. Better on average and the sounder choice, since
per-field bounds erase treatment-induced brightness changes, but not a significant gain
on 103 treatments. Plate bounds are the default from here on.

Open points seen in these runs:
- TVN still loses to the plain z-score under NSC/NSCB: whitening all 39 directions
  amplifies directions in which controls barely vary. Try keeping the top-k components.
- With plate bounds, the 99th percentile of tubulin reaches the upper clip in 403 of 852
  fields (actin: 272). Bright treated fields are saturated; a higher upper bound or no
  upper clip may keep more signal.
- NSC per MoA: Eg5 inhibitors, protein degradation and protein synthesis are at 0%,
  i.e. those treatments are matched by compound, not by mechanism.
