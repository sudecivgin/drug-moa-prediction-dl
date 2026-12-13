# Roadmap

Each phase ends with something that can be shown: a number in the results table, a figure,
or a demo. Phases 0-2 are the minimum for a credible project; 3-6 make it stand out.

## Phase 0: Data in hand
- [ ] Download the metadata (`scripts/download_bbbc021.py --metadata-only`).
- [ ] Check file names and CSV columns against the dataset page (see `docs/dataset.md`).
      If `cellmoa index` raises `SchemaError`, fix the column map in `metadata.py`.
- [ ] Build the index; record in `docs/dataset.md`: number of images, labelled
      compound-doses, MoA classes, compounds per class, batches.
- [ ] Download 2 plates, open a few fields, save a figure with the three channels
      side by side for one compound per MoA (`docs/figures/`).

## Phase 1: Classical baseline (no deep learning)
- [ ] Simple hand-made features per field: channel intensity statistics, texture,
      nuclei count (threshold on DAPI).
- [ ] `cellmoa evaluate` under Leaky / NSC / NSCB, with and without control normalisation.
- [ ] First row in the results table.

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

## Results table (to be filled)

| Features | Normalisation | Leaky | NSC | NSCB |
|---|---|---|---|---|
| hand-made | controls | | | |
| ResNet-50 ImageNet | controls | | | |
| ResNet-50 ImageNet | TVN | | | |
| fine-tuned | TVN | | | |
| self-supervised | TVN | | | |
