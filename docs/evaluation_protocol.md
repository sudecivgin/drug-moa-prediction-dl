# Evaluation protocol

## Unit of evaluation
A **treatment** is one compound at one concentration. Per-image (or per-tile) features are
reduced to one **profile per treatment** by taking the median. For NSCB, profiles are made
per treatment *and batch*, so that batches can be excluded.

## Prediction
1-nearest-neighbour with cosine similarity: a query profile takes the MoA of its most similar
valid reference profile. This is the standard protocol for BBBC021 and has no trainable
parameters, so it measures the quality of the features rather than of a classifier head.

## Valid references
| Protocol | Excluded from references |
|---|---|
| Leaky | the query itself |
| NSC   | every profile of the same compound (all doses) |
| NSCB  | every profile of the same compound, and every profile from the same batch |

A query whose MoA has no valid reference left is skipped and counted in `skipped`;
it could never be answered correctly.

## Normalisation
Fitted on DMSO controls only, so it uses no labels. Each feature is centred on the
controls of its plate and divided by the pooled control standard deviation (the spread of
all controls after centring). A per-plate standard deviation is not used: with 4 controls
per plate it is too noisy, and for 2048 CNN features some estimates come out near zero.
TVN then whitens with the control principal components that explain 95% of the control
variance.

## Uncertainty
Each accuracy comes with a 95% bootstrap interval (`Result.bootstrap_ci`). The bootstrap
resamples **compounds**, not queries, because the doses of one compound are not
independent: they tend to be right or wrong together. Two feature sets are compared with
`evaluate.paired_difference`, which resamples the same compounds for both and reports
the difference, its interval and the share of resamples in which the new one is not
ahead. Because the 12 classes are unbalanced, the balanced accuracy (mean per-MoA
accuracy) is reported too; `cellmoa evaluate --per-moa` prints the per-MoA table.

## Why the three numbers
Doses of one compound look alike for reasons unrelated to MoA, and compounds of one MoA
were often imaged in the same weeks. Leaky evaluation rewards both shortcuts.
Ljosa et al. (2013) showed the drop from same-compound to not-same-compound matching on
this dataset; Ando et al. (2017) added the not-same-batch variant.

## Training models (phase 3 onward)
Any model trained with MoA labels is trained inside leave-one-compound-out folds:
for each compound, train without it, then embed it. `splits.assert_no_compound_leakage`
is called on every fold. DMSO controls are used only for normalisation, never as a class.

## References (to read)
- Ljosa V. et al. *Comparison of methods for image-based profiling of cellular morphological responses to small-molecule treatment.* J. Biomol. Screening, 2013.
- Ando D. M., McLean C. Y., Berndl M. *Improving phenotypic measurements in high-content imaging screens.* bioRxiv, 2017.
- Pawlowski N. et al. *Automating morphological profiling with generic deep convolutional networks.* bioRxiv, 2016.
- Caron M. et al. *Emerging properties in self-supervised vision transformers* (DINO). ICCV, 2021.
- Selvaraju R. R. et al. *Grad-CAM: visual explanations from deep networks via gradient-based localization.* ICCV, 2017.
