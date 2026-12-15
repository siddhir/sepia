"""Board metadata: each model's access value, each dataset's task type, and
known-issue caveats per dataset or model.

`model_access` reads the access values from
`docs/leaderboard/content/model_facts.yaml`, where each model's facts are;
the rest is kept as data here, nowhere else.
`docs/leaderboard/build_data.py` writes them into `docs/leaderboard/data/`
through `.get()`, so a missing entry is silently None;
`tests/leaderboard/site/test_metadata.py` holds the access values to
`MODELS` and `TASK_TYPE` to `DATASETS`, each over a closed set of values.
`scripts/build_readme.py` generates the README's model and task counts
from them.
"""

from pathlib import Path

MODEL_FACTS = Path(__file__).parent / "content" / "model_facts.yaml"


def model_access() -> dict[str, str]:
    """Each model's `access` in `model_facts.yaml`: "public", "gated" or
    "internal".
    """
    import yaml

    facts = yaml.safe_load(MODEL_FACTS.read_text(encoding="utf-8")) or {}
    return {
        key: entry.get("access")
        for key, entry in (facts.get("models") or {}).items()
    }


TASK_TYPE: dict[str, str] = {
    "mihic": "Tile classification",
    "her2_ihc_40x": "Tile classification",
    "adel": "WSI classification",
    "her2match": "WSI classification",
    "her2_scanner_gt450": "WSI classification",
    "her2_scanner_at2": "WSI classification",
    "impress_her2_pcr": "WSI classification",
    "hancock": "WSI classification",
    "cish": "Segmentation",
    "ftu_256_mpp1_hpa": "Segmentation",
    # 4-class: background, malignant, benign gland, stroma (prostate
    # biopsies, HMWCK-AMACR). Reported dice is the foreground macro mean.
    "precise_256_20X": "Segmentation",
    "lynsec_256_20X": "Instance segmentation",
    "deepliif_256_20X": "Instance segmentation",
    "deepliif_bc_256_20X": "Instance segmentation",
    "lysto_256": "Tile regression",
    # WSIRegressionTask -- slide-level PD-L1 Tumor Proportion Score.
    "msk_lung_pdl1": "WSI regression",
    # WSIRegressionTask -- BCL2 % positive over one bag per patient of its
    # BCL2 TMA cores (a bag of cores, scored like a slide).
    "dlbcl_bcl2": "WSI regression",
    # PointDetectionTask -- per-class Gaussian heatmap regression,
    # peak-detected into points (sepia/tasks/point_detection.py).
    "rumc_pdl1": "Point detection",
    "rumc_nuclei": "Point detection",
    # Point detection, not instance segmentation: EndoNuke's ground truth
    # is keypoints; its instance masks were reconstructed by the authors'
    # watershed script rather than drawn by anyone. 3-class
    # (stroma/epithelium/other).
    "endonuke": "Point detection",
    # Point detection for the same reason as endonuke: the ground truth is
    # a pathologist's click, distributed as a ~25px fixed-width box, and no
    # cell outline exists anywhere in the release. 3-class
    # (cd3_immune_cell/tumor_cell/other_cell).
    "pan_tumor_tlymph": "Point detection",
    "patherea": "Point detection",
}

# A current defect in a board row's results, written into
# `docs/leaderboard/data/` (`knownIssue`, per dataset). Keep each entry
# true or remove it. A dataset's properties, such as its scope limits,
# belong in `docs/leaderboard/content/dataset_facts.yaml`, not here: an
# absent key is a healthy row.
KNOWN_ISSUES_BY_DATASET: dict[str, str] = {
    "deepliif_256_20X": (
        "Validation is region-disjoint from training (532 train / 134 val "
        "frames over 17 / 4 WSI regions): the authors' own validation "
        "folder, which shares a source crop with a training frame for 77 of "
        "its 91 frames (84.6%), is not used. Test is region-disjoint (0 "
        "frames and 0 regions shared with train), but its regions are "
        "neighbouring fields of the same two slides and no slide or patient "
        "id is released, so the column measures new fields of view, not new "
        "patients. Absolute mpq is also low for every model (0.34-0.39), so "
        "this row has little discriminative headroom: most adjacent pairs "
        "sit inside seed noise."
    ),
}

# Empty: no registered model has a caveat. Kept rather than deleted: it is
# part of the contract `docs/leaderboard/build_data.py` reads (`.get(model)` per
# model), and a caveat on a live model is the kind of thing that recurs.
KNOWN_ISSUES_BY_MODEL: dict[str, str] = {}
