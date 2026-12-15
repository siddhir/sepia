# Datasets

Sepia compares foundation models across 22 immunohistochemistry dataset entries: 18 trained entries and four external validation cohorts. The [overview](#overview) presents each one in a
paragraph. How each task type is trained and scored is in [tasks.md](tasks.md).

`make setup` downloads every dataset, and `scripts/download/<name>.py`
downloads one (see [Downloading one dataset](running.md#downloading-one-dataset)).

## Summary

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

## Overview

For each task type, we describe briefly the datasets and whether
its authors must be cited, its licence and its data source. Public source records and Hugging Face cards are linked in the entries below; Waiv's dataset mirrors are private. Each task type is described in
[tasks.md](tasks.md#task-types).

### Tile classification

#### <a id="mihic"></a>MIHIC (`mihic`)

MIHIC is a tile-level classification task over seven tissue classes: Immune cells, Necrosis, Stroma, Tumor, Alveoli, Other, Background. The cohort comprises 47 TMA sections from 114 NSCLC patients, 28–48 tissue cores per section. Cores span 12 different IHC stains: CD3, CD20, CD34, CD38, CD68, CDK4, cyclin-D1, D2-40, FAP, Ki67, P53, SMA. There are a total of 309,698 RGB tiles, each 128×128px, with a physical resolution of 0.2264µm/px, read at their native size. We use the authors' original splits: train 195,001 / val 49,260 / test 65,437. The split is drawn at tile level within the four TMA blocks: every test tile comes from a block and stain section that also contributes training tiles, and about three quarters share their core with training tiles, so the column measures tissue classification within known sections rather than generalisation to new patients. We report balanced accuracy for each model.

- **Citation:** Wang et al., MIHIC: a multiplex IHC histopathological image classification dataset for lung cancer immune microenvironment quantification, Frontiers in Immunology 15, 1334348 (2024). [doi:10.3389/fimmu.2024.1334348](https://doi.org/10.3389/fimmu.2024.1334348)
- **Licence:** CC BY 4.0. **Data:** [Zenodo](https://zenodo.org/records/10065510).
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{wang2024mihic,
  title   = {{MIHIC}: a multiplex {IHC} histopathological image classification dataset
             for lung cancer immune microenvironment quantification},
  author  = {Wang, Ranran and Qiu, Yusong and Wang, Tong and Wang, Mingkang and
             Jin, Shan and Cong, Fengyu and Zhang, Yong and Xu, Hongming},
  journal = {Frontiers in Immunology},
  volume  = {15},
  pages   = {1334348},
  year    = {2024},
  doi     = {10.3389/fimmu.2024.1334348}
}
```

</details>

#### <a id="her2_ihc_40x"></a>HER2-IHC-40x (`her2_ihc_40x`)

HER2-IHC-40x is a four-class ordinal HER2 scoring task at tile level. The cohort comprises 107 HER2 IHC breast cancer WSIs from a single Malaysian institution, scanned on a 3DHISTECH Pannoramic DESK, from which 9,940 patches of 1024×1024px were cropped within pathologist-annotated ROIs (0: 3,789 / 3+: 3,364 / 1+: 2,153 / 2+: 634). The measured resolution is ~0.125µm/px (two times finer than the dataset name suggests, confirmed with the authors), and patches are read at 256×256px (0.5µm/px exactly) for feature extraction. We use the authors' WSI-disjoint 80/20 train/test split, with a class-stratified 20% of train held out for validation: 6,474 / 1,619 / 1,847. The patches carry no WSI identifier, so the validation set shares WSIs with the training set and model selection is made on seen WSIs; the test partition is WSI-disjoint. We report quadratic-weighted kappa (`qwk`).

- **Citation:** Nabi et al., HER2-IHC-40x: A high-resolution histopathology dataset for HER2 IHC scoring in breast cancer, Data in Brief 62, 111922 (2025). [doi:10.1016/j.dib.2025.111922](https://doi.org/10.1016/j.dib.2025.111922)
- **Licence:** CC BY-SA 4.0. **Data:** [Zenodo](https://zenodo.org/records/15179608).
- **Cite the authors:** yes; attribution is a condition of CC BY-SA 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{nabi2025her2ihc40x,
  title   = {{HER2-IHC-40x}: A high-resolution histopathology dataset for
             {HER2} {IHC} scoring in breast cancer},
  author  = {Nabi, Md Serajun and Fauzi, Mohammad Faizal Ahmad and Rehman, Zaka Ur and
             Karim, Hezerul Bin Abdul and Cheah, Phaik-Leng and Chiew, Seow-Fan and
             Looi, Lai-Meng},
  journal = {Data in Brief},
  volume  = {62},
  pages   = {111922},
  year    = {2025},
  doi     = {10.1016/j.dib.2025.111922}
}
```

</details>

### Tile regression

#### <a id="lysto_256"></a>LYSTO (`lysto_256`)

LYSTO is a lymphocyte counting task: a linear head with softplus output regresses the number of lymphocytes in the central 267×267px of each tile. The cohort holds 20,000 tiles from 43 CD3/CD8 IHC WSIs (18 breast, 13 colon, 12 prostate) scanned on a 3DHISTECH Pannoramic 250 Flash II at 0.24µm/px. Counts range from 0 to 70 with a median of 1; 21% of tiles are empty. Tiles are 299×299px, resized to 256×256px (~0.28µm/px). Splits are slide-level: the 12 prostate WSIs form the test set (4,980 tiles), and the 31 breast/colon WSIs are divided by slide, stratified by organ, into 24 training WSIs (12,517 tiles) and 7 validation WSIs (2,503 tiles), making the test an organ holdout by construction. We report quadratic-weighted kappa over the challenge's count bins (0 / 1–5 / 6–10 / 11–20 / 21–50 / 51+).

- **Citation:** Jiao et al., LYSTO: The Lymphocyte Assessment Hackathon and Benchmark Dataset, IEEE Journal of Biomedical and Health Informatics 28(3), 1161–1172 (2024). [doi:10.1109/JBHI.2023.3327489](https://doi.org/10.1109/JBHI.2023.3327489)
- **Licence:** CC BY 4.0. **Data:** [Zenodo](https://zenodo.org/records/3513571).
- **Hugging Face:** `wearewaiv/lysto_256`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{jiao2024lysto,
  title   = {{LYSTO}: The Lymphocyte Assessment Hackathon and Benchmark Dataset},
  author  = {Jiao, Yiping and van der Laak, Jeroen and Albarqouni, Shadi and
             Li, Zhang and Tan, Tao and Bhalerao, Abhir and Cheng, Shenghua and
             Ma, Jiabo and Pocock, Johnathan and Pluim, Josien P. W. and
             Koohbanani, Navid Alemi and Bashir, Raja Muhammad Saad and
             Raza, Shan E Ahmed and Liu, Sibo and Graham, Simon and
             Wetstein, Suzanne and Khurram, Syed Ali and Liu, Xiuli and
             Rajpoot, Nasir and Veta, Mitko and Ciompi, Francesco},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  volume  = {28},
  number  = {3},
  pages   = {1161--1172},
  year    = {2024},
  doi     = {10.1109/JBHI.2023.3327489}
}
```

</details>

### WSI classification

#### <a id="adel"></a>ADEL (`adel`)

ADEL is a slide-level HER2 scoring task over the four ordinal classes (0/1+/2+/3+). The cohort comprises 416 HER2 IHC breast cancer WSIs (137 / 101 / 75 / 103 per class) from two Kazakhstani oncology centres, stained with the 4B5 clone and scanned on a KFB PRO 120 at 40×, yielding 175,064 tiles at a nominal 0.5µm/px. Splits are slide-level nested 5-fold cross-validation stratified on HER2 score (the release carries no patient identifier, so WSIs of one patient may fall in different folds): each fold of 83–84 WSIs is the test set once, and each model is scored on the fold it was held out from. We report quadratic-weighted kappa.

- **Citation:** Dunenova et al., Kazakhstani HER2 breast cancer digital image dataset: The ADEL dataset, Data in Brief 62, 112052 (2025). [doi:10.1016/j.dib.2025.112052](https://doi.org/10.1016/j.dib.2025.112052)
- **Licence:** CC BY 4.0. **Data:** [Zenodo](https://zenodo.org/records/15872690).
- **Hugging Face:** `wearewaiv/adel-her2`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{dunenova2025adel,
  title   = {Kazakhstani {HER2} breast cancer digital image dataset: The {ADEL} dataset},
  author  = {Dunenova, Gauhar and Sarsembayev, Aidos and Ivankov, Alexandr and
             Kaidarova, Dilyara and Kalmatayeva, Zhanna and Satbayeva, Elvira and
             Glushkova, Natalya},
  journal = {Data in Brief},
  volume  = {62},
  pages   = {112052},
  year    = {2025},
  doi     = {10.1016/j.dib.2025.112052}
}
```

</details>

#### <a id="her2match"></a>HER2match (`her2match`), ADEL's external test set

HER2match serves as ADEL's external test set. It comprises 17 HER2 IHC breast cancer WSIs (6 / 4 / 3 / 4 per class) of the HER2match cohort from the Netherlands Cancer Institute (Klöckner et al., 2025), scanned on a 3DHISTECH Pannoramic 1000 at 40× as the Zenodo deposit reports, and therefore shares neither site nor scanner vendor with ADEL. Its authors released it on Zenodo (record 15797050, CC BY-NC-SA 4.0); we use a private copy that matches that release on every slide ID, HER2 score and split membership. The 12,943 tiles at a nominal 0.5µm/px are scored in full by all 60 ADEL heads (5 outer folds × 4 inner folds × 3 seeds). There is no prediction ensembling: each head scores all 17 slides on its own, the reported value is the mean of the 60 per-head kappas (the mean of the five outer-fold means, since every outer fold has 12 heads), and the training component of the interval is the spread of those five outer-fold means. We report quadratic-weighted kappa.

- **Citation:** Klöckner et al., GANs vs. Diffusion Models for Virtual Staining with the HER2match Dataset, Deep Generative Models (DGM4MICCAI 2025), Lecture Notes in Computer Science 16128 (2026). [doi:10.1007/978-3-032-05472-2_12](https://doi.org/10.1007/978-3-032-05472-2_12)
- **Licence:** CC BY-NC-SA 4.0. **Data:** [Zenodo](https://zenodo.org/records/15797050).
- **Hugging Face:** `wearewaiv/her2match`.
- **Cite the authors:** yes; attribution is a condition of CC BY-NC-SA 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@inproceedings{klockner2025her2match,
  title     = {{GAN}s vs. Diffusion Models for Virtual Staining with the
               {HER2match} Dataset},
  author    = {Kl{\"o}ckner, Pascal and Teixeira, Jos{\'e} and Montezuma, Diana and
               Cardoso, Jaime S. and Horlings, Hugo M. and Oliveira, Sara P.},
  booktitle = {Deep Generative Models (DGM4MICCAI 2025)},
  series    = {Lecture Notes in Computer Science},
  volume    = {16128},
  pages     = {120--130},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-3-032-05472-2_12}
}
```

</details>

#### <a id="her2_scanner_gt450"></a><a id="her2_scanner_at2"></a>TUM-HER2-TwoScans (`her2_scanner_gt450`, `her2_scanner_at2`), ADEL's external test sets

The Institute of Pathology at the Technical University of Munich contributed paired scans of 200 breast cancer HER2 IHC slides, one per case and 50 per routine HER2 grade. The original scan used a Leica Aperio GT450 at 40× and the rescan a Leica Aperio AT2 at 20×. Both scanners are from the same vendor.

Registration aligns the two views of each glass slide using SIFT keypoints, an affine transform, phase correlation and local distortion correction. The evaluation uses matched 224 px tiles at 0.5 µm/px from patient tissue, excluding controls and artefacts. Each case contributes ten seeded bags of up to 1,000 tiles with identical coordinates across views. All 60 ADEL heads score every bag. The reported reference-grade QWK uses bag predictions, and its confidence interval resamples cases with all associated bags.

- **Licence:** CC BY-NC-ND 4.0, gated access.
- **Hugging Face:** `SchuefflerLab/tum-her2-twoscans`.

#### <a id="hancock"></a>HANCOCK (`hancock`)

HANCOCK is a patient-level binary task predicting tumour recurrence within three years from PD-L1 IHC TMA cores of head and neck cancer. Of the 722 patients (1,442 cores scanned on a 3DHISTECH Pannoramic 1000, 199,997 tiles at 0.5µm/px) from a single Erlangen centre, 460 carry a defined three-year label: 136 recurrences within three years and 324 recurrence-free patients with at least three years of follow-up. The other 262 are excluded: 235 without recurrence whose follow-up ends before three years, and 27 who recurred after three years (3 of them in the test partition). The latter were recurrence-free at the three-year landmark but are excluded rather than counted negative, which likely removes some of the harder negatives. We use the official test partition and carve a stratified 20% validation set from the official training partition, giving usable train 293 / val 78 / test 89 patients. We report AUROC.

- **Citation:** Dörrich et al., A multimodal dataset for precision oncology in head and neck cancer, Nature Communications 16(1), 7163 (2025). [doi:10.1038/s41467-025-62386-6](https://doi.org/10.1038/s41467-025-62386-6)
- **Licence:** CC BY 4.0. **Data:** [FAU portal](https://hancock.research.fau.eu).
- **Hugging Face:** `wearewaiv/hancock` (tiles). The raw cores are in `wearewaiv/TMA_TumorCenter_Cores`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{doerrich2025hancock,
  title   = {A multimodal dataset for precision oncology in head and neck cancer},
  author  = {D{\"o}rrich, Marion and Balk, Matthias and Heusinger, Tatjana and
             Beyer, Sandra and Mirbagheri, Hamed and Fischer, David J. and
             Kanso, Hassan and Matek, Christian and Hartmann, Arndt and Iro, Heinrich and
             Eckstein, Markus and Gostian, Antoniu-Oreste and Kist, Andreas M.},
  journal = {Nature Communications},
  volume  = {16},
  number  = {1},
  pages   = {7163},
  year    = {2025},
  doi     = {10.1038/s41467-025-62386-6}
}
```

</details>

#### <a id="impress_her2_pcr"></a>IMPRESS-pCR (`impress_her2_pcr`)

IMPRESS-pCR is a case-level binary task predicting pathologic complete response to neoadjuvant chemotherapy from PD-L1/CD163/CD8 triplex IHC WSIs. The cohort is the HER2-positive arm of the IMPRESS study: 61 of its 62 breast cancer patients, one IHC slide each at 0.4934µm/px, of which 23 show residual disease and 38 pCR. The files use Aperio .svs format; the scanner model is not reported. The 60,145 tiles are resampled to ~0.488µm/px. Splits are nested 5-fold cross-validation stratified on pCR: each fold of 12–13 patients is the test set once, and each model is scored on the fold it was held out from, so all 61 patients are tested. We report AUROC.

- **Citation:** Huang et al., Artificial intelligence reveals features associated with breast cancer neoadjuvant chemotherapy responses from multi-stain histopathologic images, npj Precision Oncology 7(1), 14 (2023). [doi:10.1038/s41698-023-00352-5](https://doi.org/10.1038/s41698-023-00352-5)
- **Licence:** not established. **Data:** [authors' link](https://tinyurl.com/IMPRESS-DATA).
- **Hugging Face:** `wearewaiv/impress_her2`.
- **Cite the authors:** yes; no licence is published, so the paper above is what to point to.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{huang2023impress,
  title   = {Artificial intelligence reveals features associated with breast cancer
             neoadjuvant chemotherapy responses from multi-stain histopathologic images},
  author  = {Huang, Zhi and Shao, Wei and Han, Zhi and Alkashash, Ahmad Mahmoud and
             De la Sancha, Carlo and Parwani, Anil V. and Nitta, Hiroaki and
             Hou, Yanjun and Wang, Tongxin and Salama, Paul and Rizkalla, Maher and
             Zhang, Jie and Huang, Kun and Li, Zaibo},
  journal = {npj Precision Oncology},
  volume  = {7},
  number  = {1},
  pages   = {14},
  year    = {2023},
  doi     = {10.1038/s41698-023-00352-5}
}
```

</details>

### WSI regression

#### <a id="msk_lung_pdl1"></a>MSK-Lung-PDL1 (`msk_lung_pdl1`)

MSK-Lung-PDL1 is a slide-level regression task predicting the PD-L1 Tumor Proportion Score (0–100) in advanced NSCLC. The same attention-MIL head emits a single softplus-activated scalar trained with MSE. The cohort comprises 155 PD-L1 IHC WSIs (clone E1L3N) from 155 patients at Memorial Sloan Kettering, scanned on an Aperio Leica GT450 and tiled at 0.5µm/px into 112,076 tiles after manual exclusion of control tissue. TPS is single-reader, takes only 13 distinct values and is zero for 38% of WSIs. Splits are slide-level nested 5-fold cross-validation stratified on TPS bucket (0 / 1–49 / ≥50): each fold of 31 WSIs is the test set once, and each model is scored on the fold it was held out from. We report Spearman correlation.

- **Citation:** Vanguri et al., Multimodal integration of radiology, pathology and genomics for prediction of response to PD-(L)1 blockade in patients with non-small cell lung cancer, Nature Cancer 3(10), 1151–1164 (2022). [doi:10.1038/s43018-022-00416-8](https://doi.org/10.1038/s43018-022-00416-8)
- **Licence:** CC BY 4.0. **Data:** [Synapse](https://www.synapse.org/Synapse:syn26642505).
- **Hugging Face:** `wearewaiv/msk_lung_pdl1`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{vanguri2022msklungpdl1,
  title   = {Multimodal integration of radiology, pathology and genomics for prediction
             of response to {PD-(L)1} blockade in patients with non-small cell lung cancer},
  author  = {Vanguri, Rami S. and Luo, Jia and Aukerman, Andrew T. and
             Egger, Jacklynn V. and Fong, Christopher J. and Horvat, Natally and
             Pagano, Andrew and Araujo-Filho, Jose de Arimateia Batista and
             Geneslaw, Luke and Rizvi, Hira and Sosa, Ramon and
             Boehm, Kevin M. and Yang, Soo-Ryum and Bodd, Francis M. and
             Ventura, Katia and Hollmann, Travis J. and Ginsberg, Michelle S. and
             Gao, Jianjiong and {MSK MIND Consortium} and
             Hellmann, Matthew D. and Sauter, Jennifer L. and
             Shah, Sohrab P.},
  journal = {Nature Cancer},
  volume  = {3},
  number  = {10},
  pages   = {1151--1164},
  year    = {2022},
  doi     = {10.1038/s43018-022-00416-8}
}
```

</details>

#### <a id="dlbcl_bcl2"></a>DLBCL-BCL2 (`dlbcl_bcl2`)

DLBCL-BCL2 is a patient-level regression task predicting the BCL2 IHC percentage of positive cells in diffuse large B-cell lymphoma, with the same head and loss. The cohort is DLBCL-Morph (Vrabac et al., 2021): 209 Stanford patients with de novo DLBCL treated with R-CHOP or R-CHOP-like therapy, each represented by two 0.6 mm cores on one of seven TMAs scanned on an Aperio AT2 at 40×. We keep the 184 patients with a BCL2 score and at least one BCL2 tile; their 7,504 tiles are cut at 0.5µm/px inside the pathologists' rectangles over the representative tumour and pooled per patient (40 tiles per patient at the median). Splits are patient-level nested 5-fold cross-validation, stratified on the death event and the BCL2 bucket over the 194 patients with a BCL2 or MYC tile and restricted to these 184. We report Spearman correlation.

- **Citation:** Vrabac et al., DLBCL-Morph: Morphological features computed using deep learning for an annotated digital DLBCL image set, Scientific Data 8, 135 (2021). [doi:10.1038/s41597-021-00915-w](https://doi.org/10.1038/s41597-021-00915-w)
- **Licence:** CC BY-NC 4.0. **Data:** [DOI](https://doi.org/10.7937/NVA3-N783).
- **Hugging Face:** `wearewaiv/dlbcl_morph_tma`.
- **Cite the authors:** yes; attribution is a condition of CC BY-NC 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{vrabac2021dlbclmorph,
  title   = {{DLBCL-Morph}: Morphological features computed using deep learning for an
             annotated digital {DLBCL} image set},
  author  = {Vrabac, Damir and Smit, Akshay and Rojansky, Rebecca and Natkunam, Yasodha and
             Advani, Ranjana H. and Ng, Andrew Y. and Fernandez-Pol, Sebastian and
             Rajpurkar, Pranav},
  journal = {Scientific Data},
  volume  = {8},
  pages   = {135},
  year    = {2021},
  doi     = {10.1038/s41597-021-00915-w}
}
```

</details>

### Segmentation

#### <a id="cish"></a>CISH (`cish`)

CISH is a binary epithelium segmentation task on IHC-stained colorectal cancer TMA cores. The cohort comprises 2,898 core images (267 physical cores) from 94 patients across 13 IHC protein markers; only the cancer-tissue IHC subset of the parent collection is used, excluding its H&E and ISH channels and normal mucosa. The 28,444 tiles are at a nominal 0.5µm/px. Splits are patient-aware, 60/20/20: train 16,718 / val 5,987 / test 5,739 tiles (56 / 19 / 19 patients). We report foreground Dice.

- **Citation:** Pettersen & Wiik, The Colorectal_Cancer_IHC_CISH_HE_Epithelium_Segmentation dataset, DataverseNO, V1 (2025). [doi:10.18710/DIGQGQ](https://doi.org/10.18710/DIGQGQ)
- **Licence:** CC0 1.0. **Data:** [DOI](https://doi.org/10.18710/DIGQGQ).
- **Hugging Face:** `wearewaiv/cish`.
- **Cite the authors:** not a condition of CC0 1.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@data{pettersen2025cish,
  title     = {The Colorectal\_Cancer\_IHC\_CISH\_HE\_Epithelium\_Segmentation dataset},
  author    = {Pettersen, Henrik Sahlin and Wiik, Erik Nesje},
  publisher = {DataverseNO},
  version   = {V1},
  year      = {2025},
  doi       = {10.18710/DIGQGQ}
}
```

</details>

#### <a id="ftu_256_mpp1_hpa"></a>FTU-HPA (`ftu_256_mpp1_hpa`)

FTU-HPA is a binary segmentation task of functional tissue units (glomeruli, crypts, white pulp, glandular acini) in DAB IHC. From the HuBMAP + HPA "Hacking the Human Body" competition we retain only the 370 HPA images (38 donors) of kidney, large intestine, prostate and spleen, dropping lung (due to annotation errors) and the HuBMAP PAS/H&E images. The 5,360 tiles are resized from 0.4 to 1.0µm/px. Splits are donor-level and organ-stratified, so every organ appears in every split: train 3,261 / val 1,141 / test 958 tiles (18 / 9 / 11 donors). Tissue is held out but staining batch is not entirely: by their HPA image ids, seven stained WSIs contribute to both train and test, carrying 108 of the 958 test tiles. We report foreground Dice.

- **Citation:** Jain et al., Segmenting functional tissue units across human organs using community-driven development of generalizable machine learning algorithms, Nature Communications 14(1), 4656 (2023). [doi:10.1038/s41467-023-40291-0](https://doi.org/10.1038/s41467-023-40291-0)
- **Licence:** CC BY 4.0. **Data:** [source](https://www.kaggle.com/competitions/hubmap-organ-segmentation).
- **Hugging Face:** `wearewaiv/ftu_256_mpp1_nolung`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{jain2023ftu,
  title   = {Segmenting functional tissue units across human organs using
             community-driven development of generalizable machine learning algorithms},
  author  = {Jain, Yashvardhan and Godwin, Leah L. and Joshi, Sripad and
             Mandarapu, Shriya and Le, Trang and Lindskog, Cecilia and
             Lundberg, Emma and B{\"o}rner, Katy},
  journal = {Nature Communications},
  volume  = {14},
  number  = {1},
  pages   = {4656},
  year    = {2023},
  doi     = {10.1038/s41467-023-40291-0}
}
```

</details>

#### <a id="precise_256_20X"></a>PRECISE (`precise_256_20X`)

PRECISE is a four-class tissue segmentation task on HMWCK-AMACR (high-molecular-weight cytokeratin + racemase) IHC of prostate needle biopsies; the paired H&E sections of the release are not used. The cohort comprises 27 WSIs (37 cores) from 25 patients, scanned on 3DHISTECH Pannoramic 250 and 1000 scanners at 0.1766µm/px, and expert pixel annotations in seven classes, with pixels outside the annotated outlines left unlabelled. We merge them into background (unlabelled pixels and artifacts), malignant (tumour together with HGPIN, intraductal carcinoma and atypical intraductal proliferation, which each cover about 0.1% of tissue in two or three patients), benign gland and stroma. Unannotated tissue is therefore trained and scored as background: the tissue filter keeps 107 tiles whose mask is entirely unlabelled (36 of them in the test set). The 11,565 tiles are resized to 0.5µm/px. Splits are patient-level: one train, validation and test split of 15, 5 and 5 patients (6,919 tiles for training, 2,338 for validation and 2,308 for testing), stratified on each patient's diagnosis and scanner. The test set remains small: one patient carries 52.1% of its malignant pixels and the two benign patients none, and one benign patient carries 79.1% of its benign-gland and 53.4% of its stroma pixels, so each class's Dice rests on one or two biopsies. It follows the single-split protocol of the other dense tasks. We report Dice averaged over the three foreground classes, each pooled over the test set.

- **Citation:** Calapaquí Terán et al., PRECISE: Benchmarking digital pathology with expert-annotated contiguous IHC–H&E serial prostate sections, Machine Learning for Biomedical Imaging 2026, 825–833 (2026). [doi:10.59275/j.melba.2026-g657](https://doi.org/10.59275/j.melba.2026-g657)
- **Licence:** CC BY 4.0. **Data:** [DOI](https://doi.org/10.5281/zenodo.20721779).
- **Hugging Face:** `wearewaiv/precise_256_20X`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{calapaqui2026precise,
  title     = {{PRECISE}: Benchmarking digital pathology with expert-annotated
               contiguous {IHC}--{H\&E} serial prostate sections},
  author    = {Calapaqu{\'\i} Ter{\'a}n, Adriana K. and Gonz{\'a}lez Bernad, Abel A. and
               Cano, Miriam Cobo and Magdaleno, Luc{\'\i}a S{\'a}nchez and
               Gonz{\'a}lez, Sara Marcos and Delgado Bolton, Roberto Carlos and
               Calvo, Jaled Moustaf{\'a} and G{\'o}mez Rom{\'a}n, Jos{\'e} Javier and
               Iglesias, Lara Lloret},
  journal   = {Machine Learning for Biomedical Imaging},
  volume    = {2026},
  pages     = {825--833},
  note      = {Special Issue on MICCAI Open Data 2026},
  year      = {2026},
  month     = sep,
  doi       = {10.59275/j.melba.2026-g657}
}
```

</details>

### Instance segmentation

#### <a id="lynsec_256_20X"></a>LyNSeC (`lynsec_256_20X`)

LyNSeC is a nuclei instance segmentation and marker classification task on IHC of diffuse large B-cell lymphoma. It comprises 379 frames (CD3, Ki67, ERG) from four cases, annotated by two trained students with 87,316 traced nuclei; of the 86,995 that remain after preprocessing, 44.8% are marker-positive. Each 512×512px frame is downsampled to one 256×256px tile at a nominal 0.5µm/px. The frames are numbered in acquisition order, and a frame-level split placed 93% of test frames next to a training frame of the same slide region; the split is therefore drawn on contiguous blocks of 12 frames, stratified on marker family and marker-positive share, with a one-frame guard band discarded wherever a held-out block meets a training one: 264 train / 51 val / 47 test frames, 17 frames scored in no split, and no held-out frame adjacent to a training frame. Since no per-frame case id is released, the split does not establish generalisation to new cases, and the column measures generalisation to new fields of view. We report mean Panoptic Quality (mPQ) over the two classes.

- **Citation:** Naji et al., HoLy-Net: Segmentation of histological images of diffuse large B-cell lymphoma, Computers in Biology and Medicine 170, 107978 (2024). [doi:10.1016/j.compbiomed.2024.107978](https://doi.org/10.1016/j.compbiomed.2024.107978)
- **Licence:** CC BY 4.0. **Data:** [DOI](https://doi.org/10.5281/zenodo.8065174).
- **Hugging Face:** `wearewaiv/lynsec_256_20X`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{naji2024holynet,
  title   = {{HoLy-Net}: Segmentation of histological images of
             diffuse large {B}-cell lymphoma},
  author  = {Naji, Hussein and Sancere, Lucas and Simon, Adrian and
             B{\"u}ttner, Reinhard and Eich, Marie-Lisa and Lohneis, Philipp and
             Bo{\.z}ek, Katarzyna},
  journal = {Computers in Biology and Medicine},
  volume  = {170},
  pages   = {107978},
  year    = {2024},
  doi     = {10.1016/j.compbiomed.2024.107978}
}
```

</details>

#### <a id="deepliif_256_20X"></a>DeepLIIF (`deepliif_256_20X`)

DeepLIIF is a nuclei instance segmentation task with Ki67-positive/negative classification on lung and bladder IHC. Its ground truth is unusual: masks are derived from co-registered multiplex immunofluorescence (DAPI, LAP2beta, Ki67) of the same section rather than drawn by hand; instances are reconstructed from the semantic mask by connected components, so touching cells of one class merge. Each 512×512px frame is downsampled to one 256×256px tile at a nominal 0.5µm/px; the 1,060 tiles contain 111,191 labelled instances (35,169 positive / 76,022 negative). We keep the authors' test folder as deposited on Zenodo (394 of the 598 test frames their paper reports, region-disjoint from training) and, because the authors' validation folder shares every one of its source regions with their training folder, re-carve the validation split at region granularity, stratified by organ: 532 train / 134 val frames over 17 and 4 disjoint regions. The test regions are neighbouring fields of the same two WSIs as the training regions; no slide or patient identifier is released. We report mPQ.

- **Citation:** Ghahremani et al., Deep learning-inferred multiplex immunofluorescence for immunohistochemical image quantification, Nature Machine Intelligence 4(4), 401–412 (2022). [doi:10.1038/s42256-022-00471-x](https://doi.org/10.1038/s42256-022-00471-x)
- **Licence:** CC BY 4.0, the licence of the DeepLIIF release. **Data:** [Zenodo record 4751737](https://zenodo.org/records/4751737); code on [GitHub](https://github.com/nadeemlab/DeepLIIF).
- **Hugging Face:** `wearewaiv/deepliif_256_20X`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{ghahremani2022deepliif,
  title     = {Deep learning-inferred multiplex immunofluorescence for
               immunohistochemical image quantification},
  author    = {Ghahremani, Parmida and Li, Yanyun and Kaufman, Arie and
               Vanguri, Rami and Greenwald, Noah and Angelo, Michael and
               Hollmann, Travis J. and Nadeem, Saad},
  journal   = {Nature Machine Intelligence},
  volume    = {4},
  number    = {4},
  pages     = {401--412},
  year      = {2022},
  doi       = {10.1038/s42256-022-00471-x}
}
```

</details>

#### <a id="deepliif_bc_256_20X"></a>DeepLIIF-BC (`deepliif_bc_256_20X`), DeepLIIF's external test set

DeepLIIF-BC (BC-DeepLIIF) contains the 41 breast-carcinoma Ki-67 IHC images released by the DeepLIIF authors with their manual segmentations in Zenodo record 4751737. It is used only as DeepLIIF's external test set: 451 frames that are 11 crop and flip variants of each base image, with 63,483 labelled cells (17,954 positive / 45,529 negative). All tiles are scored by the DeepLIIF-trained head, making this an organ shift at a fixed marker. The 451 frames are scored as independent samples, so we report mPQ with the caveat that the effective sample size is 41 rather than 451.

- **Citation:** Ghahremani et al., Deep learning-inferred multiplex immunofluorescence for immunohistochemical image quantification, Nature Machine Intelligence 4(4), 401–412 (2022). [doi:10.1038/s42256-022-00471-x](https://doi.org/10.1038/s42256-022-00471-x)
- **Licence:** CC BY 4.0, the licence of the DeepLIIF release. **Data:** [Zenodo record 4751737](https://zenodo.org/records/4751737); code on [GitHub](https://github.com/nadeemlab/DeepLIIF).
- **Hugging Face:** `wearewaiv/deepliif_bc_256_20X`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0. Cite the DeepLIIF paper and the Zenodo record.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@misc{ghahremani2021deepliif_data,
  title     = {Deep Learning-Inferred Multiplex ImmunoFluorescence for
               Immunohistochemical Image Quantification},
  author    = {Ghahremani, Parmida and Li, Yanyun and Kaufman, Arie and
               Vanguri, Rami and Greenwald, Noah and Angelo, Michael and
               Hollmann, Travis and Nadeem, Saad},
  publisher = {Zenodo},
  year      = {2021},
  url       = {https://zenodo.org/records/4751737}
}

@article{ghahremani2022deepliif,
  title     = {Deep learning-inferred multiplex immunofluorescence for
               immunohistochemical image quantification},
  author    = {Ghahremani, Parmida and Li, Yanyun and Kaufman, Arie and
               Vanguri, Rami and Greenwald, Noah and Angelo, Michael and
               Hollmann, Travis J. and Nadeem, Saad},
  journal   = {Nature Machine Intelligence},
  volume    = {4},
  number    = {4},
  pages     = {401--412},
  year      = {2022},
  doi       = {10.1038/s42256-022-00471-x}
}
```

</details>

### Point detection

#### <a id="endonuke"></a>EndoNuke (`endonuke`)

EndoNuke is a nucleus detection and classification task over two scored classes, stroma and epithelium, on estrogen- and progesterone-receptor IHC of endometrium. The 1,780 tiles from 12 cases, scanned on an Aperio AT2, carry 215,586 point-annotated nuclei (175,276 stroma / 38,536 epithelium); the 0.8% labelled "other" form an ignore class. Each tile is a fixed 100×100µm field normalised to 200×200px, giving exactly 0.5µm/px. Splits are case-level: 6 cases train (1,163 tiles), 2 cases val (264), 4 cases test (353). Validation is cases 7 and 2: case 7 for its nucleus mix, the closest to the test set's, and case 2 by a fixed rule, excluding the two cases that each hold at least 20% of the training tiles and taking the one that brings the validation mix closest to test's. These two cases carry the learning-rate search, the best-epoch selection and the threshold calibration. Detections are matched within 2.8µm, the authors' measured mean nucleus radius. We report mean per-class F1 (mF1) for each model.

- **Citation:** Naumov et al., EndoNuke: Nuclei Detection Dataset for Estrogen and Progesterone Stained IHC Endometrium Scans, Data 7(6), 75 (2022). [doi:10.3390/data7060075](https://doi.org/10.3390/data7060075)
- **Licence:** CC BY 4.0. **Data:** [source](https://endonuke.ispras.ru/).
- **Hugging Face:** `wearewaiv/endonuke`.
- **Cite the authors:** yes; attribution is a condition of CC BY 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{naumov2022endonuke,
  title   = {{EndoNuke}: Nuclei Detection Dataset for Estrogen and
             Progesterone Stained {IHC} Endometrium Scans},
  author  = {Naumov, Anton and Ushakov, Egor and Ivanov, Andrey and
             Midiber, Konstantin and Khovanskaya, Tatyana and Konyukova, Alexandra and
             Vishnyakova, Polina and Nora, Sergei and Mikhaleva, Liudmila and
             Fatkhudinov, Timur and Karpulevich, Evgeny},
  journal = {Data},
  volume  = {7},
  number  = {6},
  pages   = {75},
  year    = {2022},
  doi     = {10.3390/data7060075}
}
```

</details>

#### <a id="pan_tumor_tlymph"></a>Pan-Tumor T-Lymphocyte (`pan_tumor_tlymph`)

Pan-Tumor T-Lymphocyte is a three-class cell detection task: CD3-positive immune cells, tumour cells, other cells. The cohort comprises one ROI of about 0.5 × 0.5mm (2,215px square, about 0.26mm²) from each of 92 CD3 IHC WSIs (clone SP7) across HNSCC, NSCLC, TNBC and gastric cancer (32 / 20 / 20 / 20), scanned on a Hamamatsu NanoZoomer 2.0-HT at 0.23µm/px, with 111,720 labelled cells. Twenty ROIs, five per indication, carry three-pathologist consensus annotations and form the test set; the remaining ROIs, labelled semi-automatically, are split into train and val. The 5,888 tiles (64 per ROI) are processed at native 0.23µm/px: train 3,712 / val 896 / test 1,280 tiles over 58 / 14 / 20 ROIs. A fourth label, "diverse", marks cells the three consensus raters agreed are present but not on their type; it occurs only in the test ROIs (1,980 of 23,989 test points, 8.3%) and is an ignore region: predictions within the match radius of such a cell are discarded rather than scored. Detections are matched within 4.0µm. We report mF1.

- **Citation:** Wilm et al., Pan-tumor T-lymphocyte detection using deep neural networks: Recommendations for transfer learning in immunohistochemistry, Journal of Pathology Informatics 14, 100301 (2023). [doi:10.1016/j.jpi.2023.100301](https://doi.org/10.1016/j.jpi.2023.100301); Wilm et al., Pan-Tumor T-Lymphocyte Detection Dataset, Zenodo (2023). <https://zenodo.org/records/7500843>
- **Licence:** CC BY-NC 4.0. **Data:** [Zenodo](https://zenodo.org/records/7500843).
- **Hugging Face:** `wearewaiv/pan_tumor_tlymph`.
- **Cite the authors:** yes; attribution is a condition of CC BY-NC 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{wilm2023pantumor,
  title   = {Pan-tumor {T}-lymphocyte detection using deep neural networks:
             Recommendations for transfer learning in immunohistochemistry},
  author  = {Wilm, Frauke and Ihling, Christian and Mehes, Gabor and
             Terracciano, Luigi and Puget, Chlo{\'e} and Klopfleisch, Robert and
             Sch{\"u}ffler, Peter J. and Aubreville, Marc and Maier, Andreas and
             Mrowiec, Thomas and Breininger, Katharina},
  journal = {Journal of Pathology Informatics},
  volume  = {14},
  pages   = {100301},
  year    = {2023},
  doi     = {10.1016/j.jpi.2023.100301}
}

@dataset{wilm2023pantumordata,
  title     = {Pan-Tumor {T}-Lymphocyte Detection Dataset},
  author    = {Wilm, Frauke and Ihling, Christian and Mehes, Gabor and
               Terracciano, Luigi and Puget, Chlo{\'e} and Klopfleisch, Robert and
               Sch{\"u}ffler, Peter J. and Aubreville, Marc and Maier, Andreas and
               Mrowiec, Thomas and Breininger, Katharina},
  publisher = {Zenodo},
  year      = {2023},
  url       = {https://zenodo.org/records/7500843}
}
```

</details>

#### <a id="patherea"></a>Patherea (`patherea`)

Patherea is a three-class cell detection task on Ki-67 IHC: Ki-67-positive tumour cells, Ki-67-negative tumour cells and other cells (the release's other-positive, other-negative and normal cells merged: the first is 1.3% of all cells and its two annotators agree on it at F1 0.21, so on its own it would measure annotation noise). The cohort comprises 7,834 patches of 224 × 224px cut inside pathologist-drawn regions of Ki-67 WSIs from 29 breast carcinomas (1,330 patches, labelled independently by two pathologists) and 40 neuroendocrine tumours (20 laryngeal, pharyngeal and lung, 3,657 patches; 20 gastrointestinal, 2,847 patches), scanned on a Hamamatsu NanoZoomer S360 at 40×, with 132,811 labelled cells (32,037 Ki-67-positive tumour, 76,595 Ki-67-negative tumour, 24,179 other; 17 per patch on average, 56 at most). The source publishes no microns per pixel; the scanner's nominal 0.23µm/px serves only to express the authors' 16px matching radius as 3.68µm, and patches are read at their native 224px. We use the release's fold 1 as test (24 cases, 2,966 patches) and carve validation from its training cases per subset at case level (10 cases, 934 patches; train 35 cases, 3,934 patches); the first pathologist's labels are the reference on breast and the second's are kept as the inter-reader ceiling. We report mF1.

- **Citation:** Štepec et al., Patherea: Cell Detection and Classification for the 2020s, Medical Image Analysis 108, 103868 (2026). [doi:10.1016/j.media.2025.103868](https://doi.org/10.1016/j.media.2025.103868); Štepec et al., Patherea dataset (v1.1), Hugging Face (2025). <https://huggingface.co/datasets/ds2268/patherea>
- **Licence:** CC BY-NC 4.0. **Data:** [Hugging Face](https://huggingface.co/datasets/ds2268/patherea).
- **Hugging Face:** `wearewaiv/patherea`.
- **Cite the authors:** yes; attribution is a condition of CC BY-NC 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{stepec2024patherea,
  title   = {Patherea: Cell Detection and Classification for the 2020s},
  author  = {{\v{S}}tepec, Dejan and Jer{\v{s}}e, Maja and {\DJ}oki{\'c}, Sne{\v{z}}ana and
             Jeruc, Jera and Zidar, Nina and Sko{\v{c}}aj, Danijel},
  journal = {Medical Image Analysis},
  volume  = {108},
  pages   = {103868},
  year    = {2026},
  doi     = {10.1016/j.media.2025.103868},
  note    = {Preprint: arXiv 2412.16425}
}

@misc{stepec2024pathereadata,
  title        = {Patherea dataset (v1.1)},
  author       = {{\v{S}}tepec, Dejan and Jer{\v{s}}e, Maja and {\DJ}oki{\'c}, Sne{\v{z}}ana and
                  Jeruc, Jera and Zidar, Nina and Sko{\v{c}}aj, Danijel},
  howpublished = {Hugging Face, \url{https://huggingface.co/datasets/ds2268/patherea}},
  year         = {2025},
  note         = {CC BY-NC 4.0}
}
```

</details>

#### <a id="rumc_nuclei"></a>RUMC-Nuclei (`rumc_nuclei`)

RUMC-Nuclei is a single-class nucleus detection task on PD-L1 IHC of NSCLC from the IGNITE release. Its 135 ROIs from 52 patients span two centres (Radboud UMC, Sacro Cuore Don Calabria) and three scanners (3DHISTECH Pannoramic 250 Flash II, 85 ROIs; 3DHISTECH Pannoramic 1000, 45; Roche Ventana iScan HT, 5), with 83,498 point-annotated nuclei and a reader–reader F1 of 0.87. The 2,010 tiles are at a measured 0.4851µm/px. We keep the release's canonical test set (219 tiles / 10 patients) and re-carve the remaining patients 80/20, patient-disjoint: train 1,530 tiles / 33 patients, val 261 / 9. Detections are matched within 4.0µm. We report F1.

- **Citation:** Spronck et al., A tissue and cell-level annotated H&E and PD-L1 histopathology image dataset in non-small cell lung cancer, IEEE Journal of Biomedical and Health Informatics, 30(11), 9698–9708 (2026). [doi:10.1109/JBHI.2026.3685529](https://doi.org/10.1109/JBHI.2026.3685529)
- **Licence:** CC BY-NC-SA 4.0. **Data:** [DOI](https://doi.org/10.5281/zenodo.15674785).
- **Hugging Face:** `wearewaiv/rumc_nuclei`.
- **Cite the authors:** yes; attribution is a condition of CC BY-NC-SA 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{spronck2025ignite,
  title   = {A tissue and cell-level annotated {H\&E} and {PD-L1} histopathology
             image dataset in non-small cell lung cancer},
  author  = {Spronck, Joey and van Eekelen, Leander and van Midden, Dominique and
             Bogaerts, Joep and Tessier, Leslie and Dechering, Valerie and
             Demirel-Andishmand, Muradije and Silva de Souza, Gabriel and
             Nemeth, Roland and Munari, Enrico and Bogina, Giuseppe and
             Girolami, Ilaria and Eccher, Albino and Acs, Balazs and Boyaci, Ceren and
             Klubickova, Natalie and Looijen-Salamon, Monika and Vos, Shoko and
             Ciompi, Francesco},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  volume  = {30},
  number  = {11},
  pages   = {9698--9708},
  year    = {2026},
  doi     = {10.1109/JBHI.2026.3685529}
}
```

</details>

#### <a id="rumc_pdl1"></a>RUMC-PDL1 (`rumc_pdl1`)

RUMC-PDL1 draws on the same release for a three-class task: PD-L1-negative tumour, PD-L1-positive tumour and non-tumour cells. It comprises 344 ROIs from 75 patients across the same two centres and three scanners (3DHISTECH Pannoramic 250 Flash II, 146 ROIs; Roche Ventana iScan HT, 125; 3DHISTECH Pannoramic 1000, 73), with 845,501 point-annotated cells. Train and validation annotations are AI-assisted, whereas the test set was annotated manually; reader–reader F1 averages 0.70 (0.62 between RUMC readers, 0.75 between SCDC readers), which bounds achievable performance. The 18,218 tiles are at a measured 0.478µm/px. The canonical test set (392 tiles / 21 patients) is retained and the remaining patients re-carved 80/20, patient-disjoint: train 13,912 tiles / 43 patients, val 3,914 / 11. Detections are matched within 10.0µm. We report mF1.

- **Citation:** Spronck et al., A tissue and cell-level annotated H&E and PD-L1 histopathology image dataset in non-small cell lung cancer, IEEE Journal of Biomedical and Health Informatics, 30(11), 9698–9708 (2026). [doi:10.1109/JBHI.2026.3685529](https://doi.org/10.1109/JBHI.2026.3685529)
- **Licence:** CC BY-NC-SA 4.0. **Data:** [DOI](https://doi.org/10.5281/zenodo.15674785).
- **Hugging Face:** `wearewaiv/rumc_pdl1`.
- **Cite the authors:** yes; attribution is a condition of CC BY-NC-SA 4.0.

<details markdown="1">
<summary>BibTeX</summary>

```bibtex
@article{spronck2025ignite,
  title   = {A tissue and cell-level annotated {H\&E} and {PD-L1} histopathology
             image dataset in non-small cell lung cancer},
  author  = {Spronck, Joey and van Eekelen, Leander and van Midden, Dominique and
             Bogaerts, Joep and Tessier, Leslie and Dechering, Valerie and
             Demirel-Andishmand, Muradije and Silva de Souza, Gabriel and
             Nemeth, Roland and Munari, Enrico and Bogina, Giuseppe and
             Girolami, Ilaria and Eccher, Albino and Acs, Balazs and Boyaci, Ceren and
             Klubickova, Natalie and Looijen-Salamon, Monika and Vos, Shoko and
             Ciompi, Francesco},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  volume  = {30},
  number  = {11},
  pages   = {9698--9708},
  year    = {2026},
  doi     = {10.1109/JBHI.2026.3685529}
}
```

</details>
