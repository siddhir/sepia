# Tasks and training protocol

This page describes how the benchmark trains and scores each foundation model depending on the task and datasets. The datasets themselves are described in [datasets.md](datasets.md).


## Benchmark setup

The **primary metric** is the one the board ranks on. The **selection metric** is the
validation quantity that picks the learning rate and the best epoch
(`runner.monitor_metric`); `loss` is the training loss itself (class-weighted
where the task weights it). The splits are detailed per cohort in
[datasets.md](datasets.md).

| dataset | task | predicts | primary metric | selection metric | split |
|---|---|---|---|---|---|
| [`mihic`](datasets.md#mihic) | Tile classification | 7 nominal tissue types | `balanced_accuracy` | `loss` | authors' original split |
| [`her2_ihc_40x`](datasets.md#her2_ihc_40x) | Tile classification | HER2 0/1+/2+/3+ (ordinal) | `kappa` on classes | `loss` | authors' WSI-disjoint test; class-stratified validation from train |
| [`lysto_256`](datasets.md#lysto_256) | Tile regression | lymphocyte count (scalar) | `qwk` on bins | `mae` | slide-level; prostate WSIs as test (organ holdout) |
| [`adel`](datasets.md#adel) | WSI classification (MIL) | slide HER2 0/1+/2+/3+ | `kappa` on classes | `loss` | slide-level nested 5-fold CV, stratified on HER2 |
| [`her2match`](datasets.md#her2match) | WSI classification, `adel`'s external test | slide HER2 | `kappa` on classes | not trained | external test set, scored by all 60 `adel` heads |
| [`her2_scanner_gt450`](datasets.md#her2_scanner_gt450) | WSI classification, `adel`'s external test | slide HER2 | `kappa` on classes | not trained | external test set, scored by all 60 `adel` heads |
| [`her2_scanner_at2`](datasets.md#her2_scanner_at2) | WSI classification, `adel`'s external test | slide HER2 | `kappa` on classes | not trained | external test set, scored by all 60 `adel` heads |
| [`hancock`](datasets.md#hancock) | WSI classification (MIL) | 3-year recurrence (binary) | `auroc` | `loss` | official test partition; stratified validation from train |
| [`impress_her2_pcr`](datasets.md#impress_her2_pcr) | WSI classification (MIL) | pCR (binary) | `auroc` | `loss` | patient-level nested 5-fold CV, stratified on pCR |
| [`msk_lung_pdl1`](datasets.md#msk_lung_pdl1) | WSI regression (MIL) | PD-L1 TPS 0–100 | `spearman` | `mae` | slide-level nested 5-fold CV, stratified on TPS bucket |
| [`dlbcl_bcl2`](datasets.md#dlbcl_bcl2) | WSI regression (MIL) | BCL2 % positive 0–100 | `spearman` | `mae` | patient-level nested 5-fold CV, stratified on event and BCL2 bucket |
| [`cish`](datasets.md#cish) | Segmentation | binary epithelium mask | `dice` | `loss` | patient-aware 60/20/20 |
| [`ftu_256_mpp1_hpa`](datasets.md#ftu_256_mpp1_hpa) | Segmentation | binary FTU mask | `dice` | `loss` | donor-level, organ-stratified |
| [`precise_256_20X`](datasets.md#precise_256_20X) | Segmentation | 4-class tissue mask | `dice` (macro, 3 foreground classes) | `loss` | patient-level, stratified on diagnosis and scanner |
| [`lynsec_256_20X`](datasets.md#lynsec_256_20X) | Instance segmentation (CellViT) | nuclei + marker ± | `mpq` | `mpq` | frame-level (no case id released) |
| [`deepliif_256_20X`](datasets.md#deepliif_256_20X) | Instance segmentation (CellViT) | nuclei + marker ± | `mpq` | `mpq` | authors' test set; validation re-carved by region |
| [`deepliif_bc_256_20X`](datasets.md#deepliif_bc_256_20X) | Instance segmentation, `deepliif_256_20X`'s external test | nuclei + marker ± | `mpq` | not trained | external test set |
| [`endonuke`](datasets.md#endonuke) | Point detection | nucleus centres: stroma, epithelium | `mf1` | `mf1` | case-level |
| [`pan_tumor_tlymph`](datasets.md#pan_tumor_tlymph) | Point detection | cell centres: CD3+ immune, tumour, other | `mf1` | `mf1` | consensus ROIs as test; the rest split into train and val |
| [`patherea`](datasets.md#patherea) | Point detection | cell centres: Ki-67+ tumour, Ki-67− tumour, other | `mf1` | `mf1` | release's fold 1 as test; case-level validation |
| [`rumc_nuclei`](datasets.md#rumc_nuclei) | Point detection | nucleus centres (one class) | `mf1` | `mf1` | canonical test set; rest re-carved 80/20 by patient |
| [`rumc_pdl1`](datasets.md#rumc_pdl1) | Point detection | cell centres: PD-L1− tumour, PD-L1+ tumour, non-tumour | `mf1` | `mf1` | canonical test set; rest re-carved 80/20 by patient |

**Every backbone is frozen**. Classification, regression and MIL entries run it
once over every tile and train the head on the cached features (offline). Dense
entries (segmentation, instance segmentation, point detection) run it
online and train a DPT-style adapter (1×1 projections and learned
resamplers over four intermediate blocks, at the same relative depths for
every architecture) and a UNet-style decoder on top, jump directly to [Protocol details](#protocol-details) for more information about the heads' architectures.

### Seeds, folds and intervals

**Every entry trains three seeds per split, and each head is scored
on the test split on its own (no probability ensembling)**. For standard train, validation, test splits, the mean and standard deviation are reported over the 3 seeds. ADEL, MSK-Lung-PDL1, IMPRESS-pCR and DLBCL-BCL2 use **nested cross-validation** with five stratified folds. Every outer-test case is scored once by the 12 models (4 inner folds × 3 seeds). The mean is over the three seeds on a single split and over the 60 models on these cohorts (5 outer folders x 4 innter folds x 3 seeds) and HER2match (ADEL's external test set).

### Training

| Setting | Rule |
|---|---|
| Optimiser | AdamW, cosine schedule over the effective step budget: the minimum between the step budget and the epoch budget × steps per epoch |
| Weight decay | fixed, not searched: 0 (tile and dense heads), 1e-3 (attention-MIL heads) |
| Batch | 256 tiles (tile heads); 8 bags (MIL); 8 images (dense; 16 for CISH and PRECISE) |
| Warm-up, early stopping | set per entry; a warm-up is linear over the first 500 steps; the head scored is always the best validation epoch |
| Classification loss | inverse-frequency class-weighted cross-entropy, weights N/(K·n_c) per training split; binary endpoints: binary cross-entropy, positive-class weight n_neg/n_pos. Decisions at 0.5 then sit at the class-balanced operating point for accuracy and F1; AUROC, the binary headline metric, is threshold-free. |
| Dense augmentation | on the raw tile, before the model's normalisation: a uniformly drawn D4 symmetry (rotations by multiples of 90° and a horizontal flip, applied identically to masks, instance maps, heatmaps and point coordinates); colour jitter (brightness, contrast, saturation 0.1, hue 0.02, p = 0.5); Gaussian blur (σ 0.1 to 2, p = 0.3) |

### Learning rate and selection

Each (dataset, model) pair searches five rates on the validation split. **A search trial runs a fifth of the step budget, capped by
the epoch budget, under the final schedule compressed into its steps, with
warm-up and patience scaled by the trial-to-final ratio**. It is validated
every epoch and scored at its best epoch. Every rate starts from the first
seed's initialisation, data order and augmentation draws, **and the selected
rate serves all three seeds**. On the nested cohorts the best mean
validation score over the four inner folds sets each outer fold's rate.

The left diagram traces one (dataset, model) pair on a single split. The
right one shows the nested cohorts (ADEL, IMPRESS-pCR, MSK-Lung-PDL1,
DLBCL-BCL2): each of the five outer folds is the test set once, and the
learning rate is chosen inside the other four.

<div class="diagram-row" markdown>
<div class="diagram" markdown>

**Single split**

```mermaid
flowchart TD
    A[Dataset] --> B[Split: train / validation / test<br/>fixed in a manifest]
    B --> C[Learning-rate search<br/>5 rates, one trial each:<br/>a fifth of the step budget, seed 0's draws]
    C -->|best validation score,<br/>at each trial's best epoch| D[Selected learning rate]
    D --> E1[Seed 0: full run]
    D --> E2[Seed 1: full run]
    D --> E3[Seed 2: full run]
    E1 & E2 & E3 -->|best validation epoch restored| F[Each head scored on test on its own]
    F --> G[Reported: mean over the heads<br/>with a 95% interval]
```

</div>
<div class="diagram" markdown>

**Nested cross-validation**

```mermaid
flowchart TD
    A[Cohort] --> B[5 stratified outer folds]
    B --> C[Outer fold k = test set<br/>the 4 others = development set]
    C --> D[Development set split into 4 inner folds:<br/>each one is the validation set once]
    D --> E[Learning-rate search<br/>each of the 5 rates trained on all 4 inner folds]
    E -->|best mean validation score<br/>over the 4 inner folds| F[Learning rate of outer fold k]
    F --> G[12 heads: 4 inner folds x 3 seeds<br/>best validation epoch restored]
    G --> H[Each head scored on outer fold k on its own]
    H --> I[Outer-fold mean of 12 heads]
    I -->|repeat for k = 1..5| J[Reported: mean of the 5 outer-fold means<br/>95% interval over them, 4 degrees of freedom]
```

</div>
</div>

Classification entries select the rate and the best epoch on the same
weighted loss. The selection metric differs from the reported one on
11 of the 18 trained entries.

### Data and metrics

- Splits are the official ones when available, otherwise they are drawn
  at the highest grouping level available (patient, slide, image)
  and fixed in a manifest.
- Tiles are 256×256px at a nominal 0.5µm/px unless stated otherwise. With
  no published pixel size, 40× is taken as 0.25µm/px by convention.
- Each dataset reads its tiles at one size for every model
  (`tile_target_size`): 256px cohorts at 256px (floored to the backbone's
  patch grid, 252px for patch 14), MIHIC at its native 128px, EndoNuke at
  200px, HER2-IHC-40x at 256px, Patherea at 224px.
- Primary metrics: quadratic-weighted kappa for HER2 scoring (ordinal),
  balanced accuracy for nominal multi-class tasks, AUROC for small-cohort
  binary endpoints, per-class F1 at a physical match radius for detection.
  Tile-level multi-class tasks also report one-vs-one macro-averaged AUROC;
  slide-level ones, macro and weighted F1 and no AUROC.
- Dice and panoptic quality are pooled over the whole test split (counts
  summed before the ratio), not averaged per image.


## Task types

Each dataset belongs to one of seven task types (`TASK_TYPE` in
`docs/leaderboard/metadata.py`); each task's code is under `sepia/tasks/`.

### Tile classification

MIHIC and HER2-IHC-40x (`sepia/tasks/tile_classification.py`). Each tile
is embedded once by the frozen backbone and a linear probe (an `MLPHead`
with `hidden_dims: []`) is trained on the cached features, one label per
tile, with inverse-frequency class-weighted cross-entropy (weights
N / (K · n_c) from the training split). Early stopping on the same weighted
validation loss; a 12,500-step budget with a 500-step warm-up, batch 256.

Reports accuracy, balanced accuracy, macro F1, AUROC (one-vs-one macro on
these multi-class entries) and `kappa`, coded as `cohen_kappa_score(weights="quadratic")`.

### Tile regression

LYSTO (`sepia/tasks/tile_regression.py`). The same shape as tile
classification, but the head emits one scalar trained with MSE, and a
softplus activation keeps counts non-negative in both loss and evaluation.
Reports `mae`, `rmse`, `r2`, `spearman`, and `qwk` over the LYSTO count
bins 0 / 1–5 / 6–10 / 11–20 / 21–50 / 51+.

### WSI classification

ADEL (with external tests on HER2match, GT450 and AT2), HANCOCK and IMPRESS-pCR
(`sepia/tasks/wsi_classification.py`). Offline MIL: each slide or patient is
a bag of up to `max_tiles` = 1,000 cached tile features, pooled into one
prediction by an attention-MIL head (`ABMILHead`: a 256-unit attention
network with dropout 0.5, followed by a linear classifier on the
attention-weighted mean feature). It is trained with inverse-frequency
class-weighted cross-entropy against the slide-level label; binary
endpoints use BCE with `pos_weight = n_neg / n_pos` and decide at 0.5, so
accuracy and F1 sit at the class-balanced operating point. Early stopping
on the same weighted validation loss, batch 8. Reports accuracy, balanced
accuracy, F1 and, when binary, AUROC; multi-class entries report `kappa`,
`f1_macro` and `f1_weighted` and no AUROC.

The standard slide bags use a fixed subset of up to 1,000 tiles. For GT450 and AT2, each slide supplies ten seeded bags of up to 1,000 matched tile pairs. All ADEL heads use the same bags.

ADEL and IMPRESS-pCR, and MSK-Lung-PDL1 and DLBCL-BCL2 below, run nested
5-fold cross-validation.

### WSI regression

MSK-Lung-PDL1 and DLBCL-BCL2 (`sepia/tasks/wsi_regression.py`). The same bags
and `ABMILHead`, with the head forced to a single scalar trained with MSE
and a softplus output, since the targets are bounded below. Reports `mae`,
`rmse`, `r2` and `spearman`; early stopping on validation `mae`, ranked on
`spearman`.

### Segmentation

CISH, FTU-HPA and PRECISE (`sepia/tasks/segmentation.py`). **Online**: a
trainable UNet decoder (`UNetDecoderHead`) on the frozen backbone's
multi-level features predicts a per-pixel mask. CISH and FTU-HPA are binary
and train with 0.5·BCE + 0.5·Dice, the Dice term taken on the foreground
probability; both terms are unweighted on CISH, while on FTU-HPA, whose
units cover 16.5% of the pixels, the BCE term carries a positive-class
weight of 5.5 and the Dice term skips all-background tiles. The four-class
PRECISE trains with 0.5·cross-entropy + 0.5·Dice, both unweighted and with
the background class inside the Dice term's class average (the reported
Dice excludes it). All three train with the shared dense augmentation
([below](#dense-augmentation)).

The binary entries report foreground `dice` and `iou`; PRECISE reports
`dice` and `iou` macro-averaged over its foreground classes, each pooled
over the split, plus `dice_weighted`.

### Instance segmentation

LyNSeC and DeepLIIF, with DeepLIIF's external test set DeepLIIF-BC
(`sepia/tasks/cellvit_instance_segmentation.py`). **Online**: a
CellViT-style head has three decoder branches: nuclei versus background
(NP), horizontal and vertical distance maps (HV) and a per-pixel class map
(NC: background / marker-negative / marker-positive). It is trained with a
HoVer-Net-style loss: binary cross-entropy + Dice on the nuclei map,
cross-entropy + Dice on the class map, and on the horizontal and vertical
distance maps the mean squared error plus twice a gradient term, with
HoVer-Net's branch weights ({np: 2, hv: 1, nc: 2}). The gradient term (`HVLoss`, `sepia/tasks/loss.py`) penalises the
difference between the Sobel gradients of the predicted and true distance
maps, which sharpens the boundaries between touching nuclei. It is not
HoVer-Net's term, in three ways:

- **Which gradients.** HoVer-Net compares the horizontal map's gradient
  along x and the vertical map's along y only. Ours compares all four (each
  map along both axes); `cross_terms_only`, off here, restores the
  two-term version.
- **Which kernel.** A 3×3 Sobel kernel, unnormalised, instead of
  HoVer-Net's 5×5.
- **Which pixels.** HoVer-Net averages over nuclear pixels only. Ours
  zeroes the error outside nuclei but divides by all the tile's pixels, so
  the term shrinks on tiles with few nuclei.

As a result the MSE term and the gradient term are not on a fixed relative
scale: their ratio depends on how much of the tile is nuclei and on how
sharp the error is. On synthetic tiles the gradient term ranges from 0.02
to 1.87 times the MSE term, and exceeds it only for high-frequency error
once nuclei cover about 45% of the tile.

Ground-truth nuclei whose class value lies outside the label range (seen on
LyNSeC) are an ignore region: they are masked out of the losses, their
pixels are removed from every prediction before matching, as panoptic
quality treats void pixels, and a prediction lying mostly on them counts as
neither a true nor a false positive. At inference HoVer-Net's watershed
(Graham et al., 2019) with CellViT's 20x Sobel kernel (Hörst et al., 2024)
cuts individual nuclei from the foreground (probability > 0.5) and the H/V
maps, each labelled marker-negative or marker-positive by the class map.
Panoptic quality matches predicted to ground-truth instances one-to-one at
IoU > 0.5, strictly, as HoVer-Net does; the column reports PQ per class and
their mean, `mpq`.

`InstanceSegmentationTask` (a single 4-class map with a
marker-controlled watershed) is kept as a selectable alternative baseline.

### Point detection

EndoNuke, Pan-Tumor T-Lymphocyte, Patherea, RUMC-Nuclei and RUMC-PDL1
(`sepia/tasks/point_detection.py`) are all click-annotated, hence framed
as a point detection task. A UNet decoder
(`UNetDecoderHead`) regresses one Gaussian heatmap per real class (no
background or boundary channel), CenterNet-style, with peak width
σ = `hit_radius_px / 3` rendered from the stored points at load time. 

The decoder outputs its heatmap on the adapter's finest feature level,
which has four cells per patch along each side: one cell every 4px for a
patch-16 backbone, every 3.5px for patch 14 and every 2px for patch 8. The
heatmap is then resized bilinearly to the tile's pixels for the loss and
peak extraction, which does not add detail: two nuclei closer than about
one cell can merge into one peak. A backbone with smaller patches therefore
separates closer nuclei. This is kept on purpose: resolving dense nuclei is
part of what a finer patch grid buys, and the benchmark should credit it.

Peaks are extracted by max-pool non-maximum suppression (kernel 3) and
thresholded with one confidence threshold per class, calibrated on the
validation split before every validation scoring (so the learning-rate
search and the best-epoch selection see the calibrated score) and again on
the restored best epoch before test. Predictions are matched to ground
truth greedily (closest first) and one-to-one within `hit_radius_um / mpp`,
a physical radius converted through each cohort's pixel size, never a bare
pixel constant; per-class precision, recall and F1 are averaged into
`mf1`. Ignore classes render no target, and the predictions that land near
them are discarded. Training uses the shared dense augmentation, which
moves the heatmap and the stored points with the image (the dataset
declares `HEATMAP_KEY` / `POINTS_KEY`).

## References for the methods

- Attention-MIL (`ABMILHead`): Ilse, Tomczak and Welling, *Attention-based
  deep multiple instance learning*, ICML 2018,
  [arXiv:1802.04712](https://arxiv.org/abs/1802.04712).
- DPT-style adapter: Ranftl, Bochkovskiy and Koltun, *Vision transformers
  for dense prediction*, ICCV 2021,
  [arXiv:2103.13413](https://arxiv.org/abs/2103.13413).
- UNet decoder: Ronneberger, Fischer and Brox, *U-Net: convolutional
  networks for biomedical image segmentation*, MICCAI 2015,
  [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).
- CellViT head: Hörst et al., *CellViT: vision transformers for precise
  cell segmentation and classification*, Medical Image Analysis 2024,
  [arXiv:2306.15350](https://arxiv.org/abs/2306.15350).
- HoVer-Net loss and distance maps: Graham et al., *HoVer-Net: simultaneous
  segmentation and classification of nuclei in multi-tissue histology
  images*, Medical Image Analysis 2019,
  [doi:10.1016/j.media.2019.101563](https://doi.org/10.1016/j.media.2019.101563).
- Panoptic quality: Kirillov et al., *Panoptic segmentation*, CVPR 2019,
  [arXiv:1801.00868](https://arxiv.org/abs/1801.00868).
- Heatmap point detection: Zhou, Wang and Krähenbühl, *Objects as points*
  (CenterNet), 2019, [arXiv:1904.07850](https://arxiv.org/abs/1904.07850).

## Protocol details

The same protocol by dataset key, with the config fields and code that set
it.

### Frozen backbone, offline and online

The backbone is always frozen. Only the head is trained, plus, on the
online entries, the DPT-style `ViTAdapter` that turns four intermediate
blocks into a feature pyramid.
Entries are either **offline**, where the backbone is run once over every
tile and its feature vector cached (`FeaturesDataset`), so the head trains
on vectors, or **online**, where images pass through the backbone at every
step and the model's dense encoder (`dense_encoder`) exposes intermediate
feature levels for a dense decoder. **Offline is cheap and used for every
classification and regression entry; online is required wherever a decoder
needs multi-level features (segmentation, instance segmentation, point
detection).**

### Seeds and intervals

Each entry trains 3 seeds (`runner.n_models_per_split: 3`). Each seed's
head is scored on test on its own; the reported number is the mean of the
per-seed scores, with `_seed_std`, `_seed_n` and a Student's t-based 95% confidence interval  `_seed_ci95`
beside it. **No task ensembles probabilities**. On the nested-CV entries (adel,
impress_her2_pcr, msk_lung_pdl1, dlbcl_bcl2) the "seeds" are the 60 outer x
inner fold x seed models, each scored on its own outer fold's test set, and
`_seed_ci95` is taken over the five outer-fold means (4 degrees of
freedom), because the models of one outer fold share its test set and most
of their training data.

What an interval is taken over is written beside it: `_seed_ci95_unit`,
`_seed_ci95_n` and `_seed_ci95_std` (on validation
`val_<metric>_ci95_*`), with `ci95 = t(n-1) · std / √n` exactly. The unit
is `seeds` on a single split, `outer_folds` on the nested cohorts,
`folds_fixed_test` on plain k-fold with a fixed test set
and `outer_folds_fixed_test` on an external set scored by all 60 nested
heads (HER2match, GT450 and AT2 through ADEL: variation across fitted heads with the external test set held fixed).

### Learning rate, budgets and early stopping

Each head uses AdamW with a cosine schedule. The full budget is the smaller of
`nb_steps` and `max_epochs` × steps per epoch. The standard search rates are 3e-3, 1e-3, 3e-4, 1e-4 and 3e-5. ADEL
uses 1e-3, 1e-4, 1e-5, 3e-6 and 1e-6. Weight decay is fixed across trials.
Batches contain 256 tiles for tile heads,
8 bags for MIL heads, and 8 images for dense heads (16 for CISH and PRECISE).
The step cap binds before the epoch cap for ADEL, CISH, MIHIC, PRECISE and
RUMC-PD-L1. MIHIC, HER2-IHC-40x and LYSTO use a 500-step linear warm-up.

A search trial uses one fifth of the configured step budget, capped at the
full epoch budget. The runner scales warm-up and early-stopping patience by
the trial-to-full step ratio and validates every epoch. The best validation
epoch determines the trial score and the checkpoint used for evaluation.
Point detection calibrates thresholds before validation.

In the recorded first-fold budgets, the trial uses 20% of the full schedule
for ADEL, CISH, HANCOCK, IMPRESS-pCR, MIHIC, PRECISE and RUMC-PD-L1. The
share ranges from 23% to 66% for DLBCL-BCL2, MSK-Lung-PDL1, FTU-HPA,
Patherea, LYSTO, Pan-Tumor T-Lymphocyte and DeepLIIF. It reaches 91% for
LyNSeC, 96% for HER2-IHC-40x and 100% for EndoNuke and RUMC-Nuclei.

CISH, PRECISE and the five point-detection entries run without early stopping.
The trial uses a shorter patience on 10 of the 11 entries that enable it.
For example, ADEL uses 6 trial epochs of patience against 30 in the full
run, and FTU-HPA uses 6 against 15. HER2-IHC-40x uses 20 in both.

Where the trial is the whole run or nearly so (endonuke, rumc_nuclei;
her2_ihc_40x at 2,500 of 2,600 steps; lynsec_256_20X at 3,000 of 3,300; in
part deepliif_256_20X, at 2,000 of 3,015), seed 0's training at the
selected learning rate largely repeats the trial that selected it, so its validation
scores there are inflated by the trial selection step (but test is not).

Every learning rate starts from the same init, data order and augmentation draws,
those of the split's first seeded model. On the nested cohorts every learning rate is
trained on every inner fold of an outer fold and the best mean validation
score wins. Classification entries select on the same class-weighted loss
they train on.

### Dense augmentation

The online entries train with a uniformly drawn D4 symmetry applied to
image, masks, heatmap and points in one draw, plus colour jitter (p 0.5)
and Gaussian blur (p 0.3) on the image, applied to the raw tile before the
model's `Normalize` (`sepia/transforms/augmentation.py`).

### Primary metric

The primary metric is what `leaderboard/ranking.py` ranks on:
`runner.monitor_metric` unless `_PRIMARY_METRIC_OVERRIDES` names another.
Several entries early-stop on `loss`, a training-control quantity, and are
explicitly overridden to a task metric there. Refer to the first table of this
page for details ([Benchmark setup](#benchmark-setup)).
