<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.gif">
    <img src="docs/assets/wordmark.gif" alt="Sepia" height="180">
  </picture>
</p>

<h3 align="center">Sepia: the IHC foundation-model benchmark</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.16520"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.16520-B31B1B?logo=arxiv&logoColor=white"></a>
  <a href="https://wearewaiv.github.io/sepia/"><img alt="Documentation" src="https://img.shields.io/badge/docs-MkDocs-1A094E"></a>
  <a href="https://wearewaiv.github.io/sepia/leaderboard/"><img alt="Leaderboard" src="https://img.shields.io/badge/leaderboard-view-1B96A3"></a>
  <a href="LICENSE"><img alt="Licence: CC BY-NC 4.0" src="https://img.shields.io/badge/licence-CC%20BY--NC%204.0-lightgrey"></a>
<!-- generated:versions -->
  <a href="https://github.com/wearewaiv/sepia/releases"><img alt="Version" src="https://img.shields.io/badge/version-0.1.0-835330"></a>
  <a href="pyproject.toml"><img alt="Python" src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white"></a>
<!-- /generated:versions -->
  <a href="https://github.com/wearewaiv/sepia/actions/workflows/validate.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/wearewaiv/sepia/validate.yml?branch=main&label=CI&logo=githubactions&logoColor=white"></a>

</p>


## Overview

We introduce **Sepia**, an open evaluation framework for pathology foundation models (FMs) on IHC. It brings together 17 public datasets spanning 33 markers and 11 organ and tissue groups, organised into 22 evaluation columns across seven task families, from cell detection and segmentation to slide-level clinical endpoints.

Sepia also evaluates pathology FMs robustness using a unique paired HER2 dataset created by the Schüffler Lab (Technical University of Munich): a robustness leaderboard measures both grading agreement and feature similarity between Leica AT2 and GT450 scanners.


## Get started

Install `uv` and Git LFS, then clone the repository. This short synthetic
run needs no data download, model weights, or account:

```bash
git clone https://github.com/wearewaiv/sepia.git && cd sepia
make install
uv run python leaderboard/benchmark.py \
    --config_path leaderboard/configs/master_fake.yaml \
    --dataset mihic --model tiny_backbone
```

**For a real-data example**:

```bash
make install-bench
uv run python -m scripts.setup_repo datasets --datasets adel --datasets her2match
uv run python leaderboard/benchmark.py \
    --dataset adel --model stainnet_b --external-test her2match
```

See the [quickstart](https://wearewaiv.github.io/sepia/quickstart/) for output locations and more
examples, and [running the benchmark](https://wearewaiv.github.io/sepia/running/) for full setup and
Slurm instructions.

## Compute resources

Reference: one NVIDIA A100 80 GB per dataset job, with about 60 GB of host
RAM and 8 CPU cores. Time to benchmark one model on all 18 trained datasets
and their external tests, one dataset after another:

| Backbone | For example | Time on one A100 |
|---|---|---|
| ViT-B/14 | H0-mini, Pathryoshka-B | 15–30 hours |
| ViT-g/14 | H-optimus-0, H-optimus-1, Prov-GigaPath, Midnight-12k | 25–80 hours |

Downloads and the HER2 cross-scanner evaluation come on
top. See [Runtime](https://wearewaiv.github.io/sepia/running/#runtime).

## Datasets, tasks, models
<details>
<summary>Datasets</summary>

## Datasets

The table is the summary of the [Datasets page](https://wearewaiv.github.io/sepia/datasets/). It lists
the entries by task, each external test cohort after its parent dataset.
External cohorts are scored by heads trained on their parent dataset.
Dataset sources, licences, access requirements, splits, and limitations are
on the Datasets page. ADEL, HER2Match and the two TUM scanner cohorts are scored
by the same ADEL heads, see [running the HER2 evaluation](https://wearewaiv.github.io/sepia/running/#her2-cross-scanner-robustness).

<!-- generated:datasets -->
| dataset | task | predicts | primary metric | cohort | organ | markers | scanner | final mpp (µm/px) | final tile size (px) |
|---|---|---|---|---|---|---|---|---|---|
| `mihic` | Tile classification | 7 nominal tissue types | `balanced_accuracy` | 309,698 tiles / 47 TMA slides / 114 patients | Lung | 12 markers | Unknown | 0.2264 | 128 |
| `her2_ihc_40x` | Tile classification | HER2 0/1+/2+/3+ (ordinal) | `kappa` on classes | 9,940 tiles / 107 WSIs | Breast | HER2 | Pannoramic DESK | 0.5 | 256 |
| `lysto_256` | Tile regression | lymphocyte count (scalar) | `qwk` on bins | 20,000 tiles / 43 WSIs | Breast, colon, prostate | CD3, CD8 | P250 Flash II | 0.28 | 256 |
| `adel` | WSI classification (MIL) | slide HER2 0/1+/2+/3+ | `kappa` on classes | 416 WSIs | Breast | HER2 | KFB PRO 120 | 0.5  | 256 |
| `her2match` | WSI classification - `adel`'s external test | slide HER2 | `kappa` on classes | 17 WSIs | Breast | HER2 | P1000 | 0.5 | 256 |
| `her2_scanner_gt450` | WSI classification - `adel`'s external test | slide HER2 | `kappa` on classes | 200 WSIs | Breast | HER2 | Aperio GT450 | 0.5 | 224 |
| `her2_scanner_at2` | WSI classification - `adel`'s external test | slide HER2 | `kappa` on classes | 200 WSIs | Breast | HER2 | Aperio AT2 | 0.5 | 224 |
| `hancock` | WSI classification (MIL) | 3-year recurrence (binary) | `auroc` | 23 TMA slides, 1,442 cores / 722 patients, 460 labelled | Head and neck | PD-L1 | P1000 | 0.5 | 256 |
| `impress_her2_pcr` | WSI classification (MIL) | pCR (binary) | `auroc` | 61 WSIs / 61 patients | Breast | PD-L1, CD163, CD8 | Unknown | 0.488 | 256 |
| `msk_lung_pdl1` | WSI regression (MIL) | PD-L1 TPS 0–100 | `spearman` | 155 WSIs / 155 patients | Lung | PD-L1 | Aperio GT450 | 0.5 | 256 |
| `dlbcl_bcl2` | WSI regression (MIL) | BCL2 % positive 0–100 | `spearman` | 7 TMA slides / 184 patients | Lymphoma | BCL2 | Aperio AT2 | 0.5 | 256 |
| `cish` | Segmentation | binary epithelium mask | `dice` | 28,444 tiles / 267 TMA cores / 94 patients | Colorectal | 13 markers | Unknown | 0.5  | 256 |
| `ftu_256_mpp1_hpa` | Segmentation | binary FTU mask | `dice` | 5,360 tiles / 370 images / 38 donors | Kidney, large intestine, prostate, spleen | Unknown (DAB IHC) | Unknown | 1.0  | 256 |
| `precise_256_20X` | Segmentation | 4-class tissue mask (malignant / benign gland / stroma / background) | `dice` (macro over the 3 foreground classes) | 11,565 tiles / 27 WSIs / 25 patients | Prostate | HMWCK, AMACR | P250, P1000 | 0.5 | 256 |
| `lynsec_256_20X` | Instance segmentation (CellViT) | nuclei + marker ± | `mpq` | 362 tiles / 4 cases | Lymphoma | CD3, Ki-67, ERG | Unknown | 0.5 | 256 |
| `deepliif_256_20X` | Instance segmentation (CellViT) | nuclei + marker ± | `mpq` | 1,060 tiles | Lung, bladder | Ki-67 | Unknown | 0.5 | 256 |
| `deepliif_bc_256_20X` | Instance segmentation - external test of `deepliif_256_20X` | nuclei + marker ± | `mpq` | 451 tiles / 41 images | Breast | Ki-67 | Unknown | 0.5 | 256 |
| `endonuke` | Point detection | nucleus centres: stroma, epithelium | `mf1` | 1,780 tiles / 12 cases | Endometrium | ER, PR | Aperio AT2 | 0.5 | 200 |
| `pan_tumor_tlymph` | Point detection | cell centres: CD3+ immune cell, tumour cell, other cell | `mf1` | 5,888 tiles / 92 WSIs | Head and neck, lung, breast, stomach | CD3 | NZ 2.0-HT | 0.23 | 256 |
| `patherea` | Point detection | cell centres: Ki-67+ tumour, Ki-67− tumour, other | `mf1` | 7,834 tiles / 69 cases | Breast, larynx, pharynx, lung, GI tract | Ki-67 | NZ S360 | 0.23  | 224 |
| `rumc_nuclei` | Point detection | nucleus centres: nucleus (one class) | `mf1` | 2,010 tiles / 52 patients | Lung | PD-L1 | P250 Flash II, P1000, Ventana iScan HT | 0.485 | 256 |
| `rumc_pdl1` | Point detection | cell centres: PD-L1− tumour, PD-L1+ tumour, non-tumour | `mf1` | 18,218 tiles / 75 patients | Lung | PD-L1 | P250 Flash II, P1000, Ventana iScan HT | 0.478 | 256 |
<!-- /generated:datasets -->

</details>

<details>
<summary>Tasks and training protocol</summary>

## Tasks and training protocol

All encoders are frozen. A shared task head is trained on the training split,
selected using the validation split, and scored on the test split. [Tasks](https://wearewaiv.github.io/sepia/tasks/) describes the protocol in detail.

The primary metric is the one the board ranks on. The selection metric is the
validation quantity that picks the learning rate and the best epoch; `loss`
is the training loss itself.

<!-- generated:tasks -->
| dataset | task | predicts | primary metric | selection metric | split |
|---|---|---|---|---|---|
| [`mihic`](https://wearewaiv.github.io/sepia/datasets/#mihic) | Tile classification | 7 nominal tissue types | `balanced_accuracy` | `loss` | authors' original split |
| [`her2_ihc_40x`](https://wearewaiv.github.io/sepia/datasets/#her2_ihc_40x) | Tile classification | HER2 0/1+/2+/3+ (ordinal) | `kappa` on classes | `loss` | authors' WSI-disjoint test; class-stratified validation from train |
| [`lysto_256`](https://wearewaiv.github.io/sepia/datasets/#lysto_256) | Tile regression | lymphocyte count (scalar) | `qwk` on bins | `mae` | slide-level; prostate WSIs as test (organ holdout) |
| [`adel`](https://wearewaiv.github.io/sepia/datasets/#adel) | WSI classification (MIL) | slide HER2 0/1+/2+/3+ | `kappa` on classes | `loss` | slide-level nested 5-fold CV, stratified on HER2 |
| [`her2match`](https://wearewaiv.github.io/sepia/datasets/#her2match) | WSI classification, `adel`'s external test | slide HER2 | `kappa` on classes | not trained | external test set, scored by all 60 `adel` heads |
| [`her2_scanner_gt450`](https://wearewaiv.github.io/sepia/datasets/#her2_scanner_gt450) | WSI classification, `adel`'s external test | slide HER2 | `kappa` on classes | not trained | external test set, scored by all 60 `adel` heads |
| [`her2_scanner_at2`](https://wearewaiv.github.io/sepia/datasets/#her2_scanner_at2) | WSI classification, `adel`'s external test | slide HER2 | `kappa` on classes | not trained | external test set, scored by all 60 `adel` heads |
| [`hancock`](https://wearewaiv.github.io/sepia/datasets/#hancock) | WSI classification (MIL) | 3-year recurrence (binary) | `auroc` | `loss` | official test partition; stratified validation from train |
| [`impress_her2_pcr`](https://wearewaiv.github.io/sepia/datasets/#impress_her2_pcr) | WSI classification (MIL) | pCR (binary) | `auroc` | `loss` | patient-level nested 5-fold CV, stratified on pCR |
| [`msk_lung_pdl1`](https://wearewaiv.github.io/sepia/datasets/#msk_lung_pdl1) | WSI regression (MIL) | PD-L1 TPS 0–100 | `spearman` | `mae` | slide-level nested 5-fold CV, stratified on TPS bucket |
| [`dlbcl_bcl2`](https://wearewaiv.github.io/sepia/datasets/#dlbcl_bcl2) | WSI regression (MIL) | BCL2 % positive 0–100 | `spearman` | `mae` | patient-level nested 5-fold CV, stratified on event and BCL2 bucket |
| [`cish`](https://wearewaiv.github.io/sepia/datasets/#cish) | Segmentation | binary epithelium mask | `dice` | `loss` | patient-aware 60/20/20 |
| [`ftu_256_mpp1_hpa`](https://wearewaiv.github.io/sepia/datasets/#ftu_256_mpp1_hpa) | Segmentation | binary FTU mask | `dice` | `loss` | donor-level, organ-stratified |
| [`precise_256_20X`](https://wearewaiv.github.io/sepia/datasets/#precise_256_20X) | Segmentation | 4-class tissue mask | `dice` (macro, 3 foreground classes) | `loss` | patient-level, stratified on diagnosis and scanner |
| [`lynsec_256_20X`](https://wearewaiv.github.io/sepia/datasets/#lynsec_256_20X) | Instance segmentation (CellViT) | nuclei + marker ± | `mpq` | `mpq` | frame-level (no case id released) |
| [`deepliif_256_20X`](https://wearewaiv.github.io/sepia/datasets/#deepliif_256_20X) | Instance segmentation (CellViT) | nuclei + marker ± | `mpq` | `mpq` | authors' test set; validation re-carved by region |
| [`deepliif_bc_256_20X`](https://wearewaiv.github.io/sepia/datasets/#deepliif_bc_256_20X) | Instance segmentation, `deepliif_256_20X`'s external test | nuclei + marker ± | `mpq` | not trained | external test set |
| [`endonuke`](https://wearewaiv.github.io/sepia/datasets/#endonuke) | Point detection | nucleus centres: stroma, epithelium | `mf1` | `mf1` | case-level |
| [`pan_tumor_tlymph`](https://wearewaiv.github.io/sepia/datasets/#pan_tumor_tlymph) | Point detection | cell centres: CD3+ immune, tumour, other | `mf1` | `mf1` | consensus ROIs as test; the rest split into train and val |
| [`patherea`](https://wearewaiv.github.io/sepia/datasets/#patherea) | Point detection | cell centres: Ki-67+ tumour, Ki-67− tumour, other | `mf1` | `mf1` | release's fold 1 as test; case-level validation |
| [`rumc_nuclei`](https://wearewaiv.github.io/sepia/datasets/#rumc_nuclei) | Point detection | nucleus centres (one class) | `mf1` | `mf1` | canonical test set; rest re-carved 80/20 by patient |
| [`rumc_pdl1`](https://wearewaiv.github.io/sepia/datasets/#rumc_pdl1) | Point detection | cell centres: PD-L1− tumour, PD-L1+ tumour, non-tumour | `mf1` | `mf1` | canonical test set; rest re-carved 80/20 by patient |
<!-- /generated:tasks -->

Every head is trained under the same rules:

<!-- generated:training -->
| Setting | Rule |
|---|---|
| Optimiser | AdamW, cosine schedule over the effective step budget: the minimum between the step budget and the epoch budget × steps per epoch |
| Weight decay | fixed, not searched: 0 (tile and dense heads), 1e-3 (attention-MIL heads) |
| Batch | 256 tiles (tile heads); 8 bags (MIL); 8 images (dense; 16 for CISH and PRECISE) |
| Warm-up, early stopping | set per entry; a warm-up is linear over the first 500 steps; the head scored is always the best validation epoch |
| Classification loss | inverse-frequency class-weighted cross-entropy, weights N/(K·n_c) per training split; binary endpoints: binary cross-entropy, positive-class weight n_neg/n_pos. Decisions at 0.5 then sit at the class-balanced operating point for accuracy and F1; AUROC, the binary headline metric, is threshold-free. |
| Dense augmentation | on the raw tile, before the model's normalisation: a uniformly drawn D4 symmetry (rotations by multiples of 90° and a horizontal flip, applied identically to masks, instance maps, heatmaps and point coordinates); colour jitter (brightness, contrast, saturation 0.1, hue 0.02, p = 0.5); Gaussian blur (σ 0.1 to 2, p = 0.3) |
<!-- /generated:training -->

</details>

<details>
<summary>Supported foundation models</summary>

## Supported foundation models

The table is the one on the [Models page](https://wearewaiv.github.io/sepia/models/).
Access says how the weights are distributed: public weights download without
an account, gated ones after the provider's access request on Hugging Face,
and internal ones are not distributed. GFLOPs/tile is the forward compute of
one 256 px tile as the benchmark feeds it, counted by `scripts/count_flops.py`.
[Adding a model](https://wearewaiv.github.io/sepia/adding_a_model/) explains how to register a new one.

<!-- generated:models -->
| Model | Organisation | Architecture | Method | Details | Params (M) | GFLOPs/tile | Pretraining stain | Pretraining corpus | Access | Links |
|---|---|---|---|---|---|---|---|---|---|---|
| `conch_v1_5` CONCH v1.5 | Mahmood Lab, Harvard Medical School / Brigham and Women's Hospital | ViT-L/16 | CoCa | vision tower | 307 | 162.9 | H&E+IHC | 1.26M histology image-caption pairs, CoCa objective, 20 epochs (extension of CONCH's 1.17M PMC-OA pairs) | gated | [paper](https://www.nature.com/articles/s41591-025-03982-3) · [card](https://huggingface.co/MahmoodLab/TITAN) |
| `genbio_pathfm` GenBio-PathFM | GenBio AI | ViT-g/16 | JEDI (JEPA + DINO) | DINOv3-based, 40 blocks, embed 1536, 24 heads | 1100 | 1824.3 | H&E+IHC | ~177k public WSIs from four open-access sources: HistAI 112k (about 92.4k H&E and 20.3k IHC), TCGA 32k, GTEx 25k, REG challenge 8k; ~400M tiles (paper, Tables B8 and B12) | public | [paper](https://www.biorxiv.org/content/10.64898/2026.03.17.712534v1) · [card](https://huggingface.co/genbio-ai/genbio-pathfm) |
| `gigapath` Prov-GigaPath | Microsoft Research + Providence Health | ViT-g/14 | DINOv2 | tile encoder | 1100 | 598.9 | H&E+IHC | Prov-Path: 1,384,860,229 tiles (256px, 20x) from 171,189 WSIs, >30,000 patients, 31 tissue types, 28 cancer centres | public | [paper](https://www.nature.com/articles/s41586-024-07441-w) · [card](https://huggingface.co/prov-gigapath/prov-gigapath) |
| `gpfm` GPFM | HKUST (SmartLab) | ViT-L/14 | distillation | experts UNI, Phikon, CONCH, plus self-distillation (DINOv2 configuration) | 303 | 207.1 | H&E | 190,212,668 patches from 72,280 public WSIs, 34 tissue types, 33 public datasets (TCGA, CPTAC, CAMELYON16/17, PANDA, BRACS, UBC-OCEAN, IMP-CRS-2024, EBRAINS, NCT-CRC-HE-100K, BACH, BreakHis, UniToPatho, CRC-MSI, ...) | public | [paper](https://www.nature.com/articles/s41551-025-01488-4) · [card](https://huggingface.co/majiabo/GPFM) |
| `h0_mini` H0-mini | Bioptimus + Owkin | ViT-B/14 | distillation | teacher H-optimus-0; DINOv2 + iBOT losses | 85.7 | 60.2 | H&E | 43M tiles (224px, 20x) from 6,093 TCGA slides covering 16 cancer sites (distillation set); teacher H-optimus-0 | public | [paper](https://arxiv.org/abs/2501.16239) · [card](https://huggingface.co/bioptimus/H0-mini) |
| `hibou_l` Hibou-L | HistAI | ViT-L/14 | DINOv2 | registers | 307 | 210.0 | H&E+IHC | 1,138,905 WSIs (936,441 H&E + 202,464 non-H&E) from 306,400 cases, plus 2,676 cytology slides; 1.2B clean patches used for Hibou-L | gated | [paper](https://arxiv.org/abs/2406.05074) · [card](https://huggingface.co/histai/hibou-L) |
| `hoptimus0` H-optimus-0 | Bioptimus | ViT-g/14 | DINOv2 | 4 registers | 1100 | 772.3 | H&E | >500,000 H&E WSIs (proprietary); tiles at 0.5 mpp | public | [card](https://huggingface.co/bioptimus/H-optimus-0) |
| `hoptimus1` H-optimus-1 | Bioptimus | ViT-g/14 | not stated | 4 registers (DINOv2); as H-optimus-0, per the card's 1536-d output and loading code | 1100 | 772.3 | H&E | >1M slides from >800k patients (proprietary); tiles at 0.5 mpp | gated | [paper](https://doi.org/10.1158/1538-7445.AM2026-LB174) · [card](https://huggingface.co/bioptimus/H-optimus-1) |
| `kaiko_vit_b8` Kaiko ViT-B/8 | kaiko.ai | ViT-B/8 | DINO | — | 86 | 213.1 | H&E | ~29k open-access TCGA FFPE + flash-frozen diagnostic slides, 32 cancer types; ~1e8 distinct patches via online patching | public | [paper](https://arxiv.org/abs/2404.15217) · [card](https://huggingface.co/1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms) |
| `mettle` Mettle (H-optimus-0 scanner-robust fine-tune) | Slideflow Labs | ViT-g/14 | not stated | 4 registers (H-optimus-0's DINOv2 ViT) plus a CLS refinement head (16 rank-8 atoms, hidden 256) | 1100 | 772.3 | H&E | Base: H-optimus-0 (>500,000 H&E WSIs). Fine-tune for consistency across scanners and staining: data not stated on the card | public | [card](https://huggingface.co/slideflow-labs/Mettle) |
| `mettle15` METTLE 1.5 (H-optimus-0 scanner-robust fine-tune) | Slideflow Labs | ViT-g/14 | tempering (LoRA fine-tuning on registered cross-scanner and cross-stain image pairs) | 4 registers (H-optimus-0's DINOv2 ViT) plus a CLS refinement head (16 rank-8 atoms, hidden 256) | 1100 | 772.3 | H&E | Base: H-optimus-0 (>500,000 H&E WSIs). Tempering: public registered collections SCORPION, PLISM and ten prostate specimens from PAR (preprint, Results) | — | [paper](https://arxiv.org/abs/2611.31536) · [card](https://huggingface.co/slideflow-labs/mettle-1.5) |
| `midnight` Midnight-12k | kaiko.ai | ViT-g/14 | DINOv2 | 518px position grid | 1100 | 762.6 | H&E | 12k TCGA FFPE WSIs from 32 cancer types; 384M tiles drawn over 1M iterations | public | [paper](https://arxiv.org/abs/2504.05186) · [card](https://huggingface.co/kaiko-ai/midnight) |
| `nemo_open` Nemo-Open | Octopath AI | ViT-H/14 | not stated | UNI2-h's (embed 1536, 24 heads, SwiGLU FFN, 8 registers), the encoder of an RF-DETR 2XLarge cell detector | 681 | 469.5 | H&E+IHC | Base: UNI2-h (>200M tiles from >300k H&E and IHC WSIs). Fine-tune: supervised IHC cell detection, 8 cell classes; octopath.ai/nemo states 2.3M annotated cells, no slide count | gated | [card](https://huggingface.co/octopath-ai/Nemo-Open) |
| `omni_l` OMNI-L | Boutaj et al. (NeurIPS 2026) | ViT-L/14 | distillation | a mixture-of-experts tail (last 5 of 24 blocks, 5 experts, top-2) and 10 teacher tokens in place of a CLS | 330 | 180.2 | H&E | 10M tiles from 10k TCGA WSIs, distilled from 10 teachers: H-optimus-1, Virchow2, UNI2-h, Prov-GigaPath, Kaiko ViT-B/8, CONCH v1.5, Hibou-L, H0-mini, KEEP, DINOv3 ViT-L/16 | public | [paper](https://arxiv.org/abs/2610.12574) · [card](https://huggingface.co/sofieneb/omni-large) |
| `pathryoshka_b` Pathryoshka-B | Technical University of Munich (Schüffler Lab, AI for Pathology) | ViT-B/14 | distillation | 4 registers; teachers UNI2-h, H-optimus-1, Virchow2 (RADIO-style), nested/Matryoshka embeddings | 86 | 60.2 | H&E | 243M tiles from 158,233 H&E WSIs (internal), 10x/20x/40x; teachers UNI2-h, H-Optimus-1, Virchow2 | gated | [paper](https://arxiv.org/abs/2511.23204) · [card](https://huggingface.co/SchuefflerLab/Pathryoshka-B) |
| `phikon_v2` Phikon-v2 | Owkin | ViT-L/16 | DINOv2 | — | 307 | 162.1 | H&E | PANCAN-XL: 456,060,584 tiles (224px, 20x) from 58,359 WSIs (~60k) across 132 public cohorts (TCGA 29,502; GTEx 13,302; CPTAC 6,193; ...) + 4 internal datasets | public | [paper](https://arxiv.org/abs/2409.09173) · [card](https://huggingface.co/owkin/phikon-v2) |
| `rudolfv2` RudolfV-2 | Aignostics | ViT-g/8 | DINOv2 | 8 registers, 2D RoPE, QK-norm, SwiGLU; DINOv3 improvements | 1100 | 2602.5 | H&E+IHC | >300k de-identified WSIs from Charité Universitätsmedizin Berlin and LMU Munich; tiles at 0.25/0.5/1.0/2.0 mpp | gated | [paper](https://cdn.prod.website-files.com/67adb01f31489469b513304a/6a74e2f9f1d4aef06489a3f1_RudolfV_2_260806.pdf) · [card](https://huggingface.co/Aignostics/RudolfV-2) |
| `squall` Squall | Waiv | ViT-g/8 | DINOv2 | 4 registers | 1100 | 2591.4 | H&E+IHC | Input pool: 17,446 curated IHC slide IDs plus 11,642 TCGA H&E slide IDs before sharding (29,088 total). The weights are private. | internal | [card](https://huggingface.co/wearewaiv/squall) |
| `stainnet_b` StainNet-Base | Tsinghua Shenzhen International Graduate School / CityU (Dongguan) / Nantong University (HF user JWonderLand) | ViT-B/16 | DINO | — | 85.8 | 46.4 | IHC | 1,418,938 patches from 20,231 IHC and special-stain WSIs in the public HISTAI database | public | [paper](https://arxiv.org/abs/2512.10326) · [card](https://huggingface.co/JWonderLand/StainNet-Base) |
| `uni` UNI | Mahmood Lab, Harvard Medical School / Brigham and Women's Hospital | ViT-L/16 | DINOv2 | — | 307 | 162.1 | H&E | Mass-100K: 100,130,900 tiles (75.8M at 256px + 24.3M at 512px, 20x) from 100,402 WSIs (MGH/BWH + GTEx) | gated | [paper](https://www.nature.com/articles/s41591-024-02857-3) · [card](https://huggingface.co/MahmoodLab/UNI) |
| `uni2h` UNI2-h | Mahmood Lab, Harvard Medical School / Brigham and Women's Hospital | ViT-H/14 | DINOv2 | custom; embed 1536, 24 heads, SwiGLU FFN, 8 registers | 681 | 469.5 | H&E+IHC | >200M tiles from >300k H&E and IHC WSIs, Mass General Brigham | gated | [paper](https://www.nature.com/articles/s41591-024-02857-3) · [card](https://huggingface.co/MahmoodLab/UNI2-h) |
| `virchow` Virchow | Paige AI + Microsoft Research | ViT-H/14 | DINOv2 | 32 layers, embed 1280, 16 heads, SwiGLU, LayerScale | 632 | 427.0 | H&E | 1.5M WSIs from Memorial Sloan Kettering Cancer Center, tiles at 0.5 mpp (20x) | gated | [paper](https://www.nature.com/articles/s41591-024-03141-0) · [card](https://huggingface.co/paige-ai/Virchow) |
| `virchow2` Virchow2 | Paige AI + Microsoft Research | ViT-H/14 | DINOv2 | 4 registers (32 layers, embed 1280, 16 heads, SwiGLU) | 632 | 432.4 | H&E+IHC | 3.1M biopsy and resection WSIs from 225,401 patients (MSKCC + ~15% of WSIs from other institutions worldwide), ~2B tiles at 5x/10x/20x/40x | gated | [paper](https://arxiv.org/abs/2408.00738) · [card](https://huggingface.co/paige-ai/Virchow2) |
<!-- /generated:models -->

</details>

## Repository layout

| Path | Contents |
|---|---|
| `sepia/` | datasets, transforms, tasks, heads, feature extraction, and storage |
| `leaderboard/` | benchmark CLI, registries, and run configurations |
| `scripts/` | dataset setup, downloads, validation, and report builders |
| `data/out/results/` | committed per-dataset/model results used by the board |
| `docs/` | guides, source facts, and the generated leaderboard page |

A run writes datasets, features, and run records under `OUTPUT_DIR` (default:
`data/out/`). The committed results under `data/out/results/` are not overriden by `OUTPUT_DIR`. [Results format](https://wearewaiv.github.io/sepia/results_format/) describes both.

## Contributing

Contributions are welcome ! To get a model onto the leaderboard, register it
following [Adding a model](https://wearewaiv.github.io/sepia/adding_a_model/), score it with
`leaderboard/benchmark.py`, and open an issue with your `final_results.json`
files. Report any problem with the benchmark, a published number you believe
is wrong included, in an issue. [CONTRIBUTING.md](https://wearewaiv.github.io/sepia/contributing/) gives the
details and the development setup.

## Citation

If you use Sepia in your work, please cite:

```bibtex
@misc{filiot2026sepia,
  title         = {Sepia: A Public Framework for Evaluating Pathology Foundation Models on Immunohistochemistry},
  author        = {Filiot, Alexandre and Thaeter, Oskar and Gaury, Valentin and Reboud, Jean-Fran{\c{c}}ois and Samuelsson, Elin and Castel, Debora and Boulet, Axel and Mestl, Julia and St{\"o}gbauer, Fabian and Lubrano, M{\'e}lanie and Schmauch, Beno{\^i}t and Guillou, Lionel and Sch{\"u}ffler, Peter},
  year          = {2026},
  eprint        = {2612.16520},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.16520}
}
```

## Acknowledgements

Dataset and model creators are credited on the [Datasets page](https://wearewaiv.github.io/sepia/datasets/) and [Models page](https://wearewaiv.github.io/sepia/models/). We acknowledge access to IDRIS's Jean Zay
HPC system through the GENCI allocation 2026-A0201012519. Schüffler Lab (Technical University of Munich) provided the paired HER2 dataset.


## Licence

This repository is released under the Creative Commons
Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0); see
[`LICENSE`](LICENSE). Dataset and model licences are set by their providers.

<div align="center">
  <p>Developed by <a href="https://waiv.com/"><img src="docs/assets/logos/waiv.png" alt="Waiv" height="22" align="absmiddle"></a> in collaboration with the <a href="https://schuefflerlab.org/"><img src="docs/assets/logos/schuefflerlab.png" alt="" height="28" align="absmiddle"> Schüffler Lab</a>.</p>
</div>
