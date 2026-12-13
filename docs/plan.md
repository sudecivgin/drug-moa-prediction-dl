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

| Features | Normalisation | Leaky | NSC | NSCB |
|---|---|---|---|---|
| hand-made (39) | none | 33.0% | 25.2% | 23.8% |
| hand-made (39) | controls | 71.8% | 30.1% | 27.7% |
| hand-made (39) | TVN | 81.6% | 26.2% | 22.8% |
| ResNet-50 ImageNet | controls | | | |
| ResNet-50 ImageNet | TVN | | | |
| fine-tuned | TVN | | | |
| self-supervised | TVN | | | |
