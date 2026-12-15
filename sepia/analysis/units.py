"""The independent resampling unit of each column's test set.

A test-set bootstrap must resample what was sampled independently: the
patient, slide, source image or acquisition block, never the tile -- tiles
of one patient are not independent draws, and resampling them as if they
were understates the interval by about the square root of the tiles per
unit (`sepia.datasets.deepliif.base_image_id`). No run records the unit, so
it is recovered here from the stored `sample_id` and committed files only.

Each recipe raises on an id it does not recognise rather than guessing.
Where the unit cannot be recovered, the recipe falls back to the finest
defensible unit and says so (`verified=False`); a column with no grouping at
all resamples samples, under the name `FALLBACK_UNIT`, so the output never
reads as if it had been grouped. Counts are those of the committed splits.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable
from dataclasses import dataclass

from sepia.datasets.deepliif import base_image_id
from sepia.utils import Path

#: The unit name of a column whose grouping is not recorded anywhere.
FALLBACK_UNIT = "sample (no grouping recorded)"


@dataclass(frozen=True)
class UnitRecipe:
    #: What one unit is, as printed beside every interval.
    name: str
    unit_of: Callable[[str], str]
    #: Where the unit comes from, or why it could not be recovered.
    source: str
    #: False for a fallback or a best guess.
    verified: bool = True


def _match(pattern: str, column: str) -> Callable[[str], str]:
    regex = re.compile(pattern)

    def unit_of(sample_id: str) -> str:
        match = regex.match(sample_id)
        if match is None:
            raise ValueError(
                f"{column}: sample_id {sample_id!r} does not match "
                f"{pattern!r}; its unit is unknown."
            )
        return "_".join(g for g in match.groups() if g is not None)

    return unit_of


def _identity(sample_id: str) -> str:
    return sample_id


#: The `_{x:05d}_{y:05d}` tile-origin suffix the tiling scripts append.
_TILE_SUFFIX = re.compile(r"_\d{5}_\d{5}$")


def strip_tile_suffix(sample_id: str) -> str:
    """The frame/ROI/image id of a tile id, which the tilers suffix with
    the tile's origin `_XXXXX_YYYYY`.
    """
    stripped = _TILE_SUFFIX.sub("", sample_id)
    if stripped == sample_id:
        raise ValueError(f"{sample_id!r} has no _XXXXX_YYYYY tile suffix.")
    return stripped


def _lynsec_block(sample_id: str) -> str:
    # Frames are numbered 0-378 and split in blocks of 12 consecutive
    # frames of the full numbered list, guard frames included
    # (block_size in the split's metadata), so the frame number // 12 is
    # the block.
    return f"block{int(strip_tile_suffix(sample_id)) // 12:02d}"


def _deepliif_bc_image(sample_id: str) -> str:
    return base_image_id(strip_tile_suffix(sample_id))


def _ftu_image(sample_id: str) -> str:
    return strip_tile_suffix(sample_id)


def _pan_tumor_roi(sample_id: str) -> str:
    return strip_tile_suffix(sample_id)


_MIHIC_FILE = _match(r"^(\d{4})-(.+)-(\d+)-\d+$", "mihic")


def _mihic_core(sample_id: str) -> str:
    # Match the file name alone: the generator writes path ids, the
    # committed metadata.csv bare stems.
    return _MIHIC_FILE(sample_id.rsplit("/", 1)[-1])


def _fallback(why: str) -> UnitRecipe:
    return UnitRecipe(FALLBACK_UNIT, _identity, why, verified=False)


#: Column (as the board names it) -> its unit. One entry per ranked column.
RESAMPLING_UNITS: dict[str, UnitRecipe] = {
    # --- Single split, tile level --------------------------------------------
    # `test/Immune cells/0009-CD20-12-11`: the generator keys a sample by
    # its path, as one stem is filed under several class folders
    # (`generate_mihic.step2_generate_metadata`). The file name is
    # `{block}-{stain}-{n}-{m}` (stains may hold hyphens, `D2-40`). The 114
    # patients are not recorded. Block-stain-n is the closest grouping (697
    # test groups, 46 sections, 4 blocks), and n may be an ROI rather than a
    # core (up to 79 per section against 28-48 cores). The official split is
    # tile-level, so groups also straddle splits.
    "mihic": UnitRecipe(
        "core (block-stain-core from the id; best guess, patients not recorded)",
        _mihic_core,
        "file name of the id; 114 patients not recorded, split is tile-level",
        verified=False,
    ),
    # `test_data_wsi/class_3+/her2-3+-score_test_375`; 21 test WSIs per the
    # docs, but neither the id nor metadata.csv names the WSI.
    "her2_ihc_40x": _fallback("WSI not recorded in the ids or metadata.csv"),
    # `prostate_8_01234` = `{organ}_{slide}_{tile index}` (the Hub
    # mirror's ids): 12 prostate test slides.
    "lysto_256": UnitRecipe(
        "slide",
        _match(r"^([a-z]+)_(\d+)_\d+$", "lysto_256"),
        "organ_slide prefix of the id (preprocess_lysto.py)",
    ),
    # --- Nested and external WSI cohorts: one row per slide/case -------------
    # `HER2_001`: one MIL bag per slide (`sepia/datasets/adel.py`); patient
    # ids are not released, so slide = patient is assumed, not known.
    "adel": UnitRecipe(
        "slide (patient not recorded)",
        _identity,
        "sample_id is the slide; patient ids are not released",
        verified=False,
    ),
    # `001`: 17 slides, all scored (AllSamplesTestProvider).
    "her2match": UnitRecipe(
        "slide",
        _identity,
        "sample_id is the slide; patient ids are not released",
        verified=False,
    ),
    # `a3f09c12_d3`: draw 3 of slide a3f09c12; 200 slides, one per case.
    "her2_scanner_gt450": UnitRecipe(
        "case",
        _match(r"^([0-9a-f]{8})_d\d+$", "her2_scanner_gt450"),
        "sample_id is the case and the draw",
    ),
    "her2_scanner_at2": UnitRecipe(
        "case",
        _match(r"^([0-9a-f]{8})_d\d+$", "her2_scanner_at2"),
        "sample_id is the case and the draw",
    ),
    # `063`: one slide per case (`sepia/datasets/impress_her2.py`).
    "impress_her2_pcr": UnitRecipe("case", _identity, "sample_id is the case"),
    # `2215102`: 155 slides from 155 patients.
    "msk_lung_pdl1": UnitRecipe(
        "patient", _identity, "sample_id is the slide = patient"
    ),
    # `218`: one bag per patient (`sepia/datasets/hancock.py`); 89 / 147 test.
    "hancock": UnitRecipe("patient", _identity, "sample_id is the patient"),
    # `13901`: one bag per patient (`sepia/datasets/dlbcl_morph.py`), the
    # release's patient_id, which its clinical table and ROI file both key
    # on.
    "dlbcl_bcl2": UnitRecipe("patient", _identity, "sample_id is the patient"),
    # --- Dense tasks: tiles of frames, ROIs, images --------------------------
    # `CD44_A043-4_01280_00000` = `{marker}_{patient}-{core}_{x}_{y}`
    # (`sepia/datasets/cish.py`); the 19 test patients equal the split's
    # `test_patients`.
    "cish": UnitRecipe(
        "patient",
        _match(r"^[A-Za-z0-9]+_([A-Za-z0-9]+)-\d+_\d{5}_\d{5}$", "cish"),
        "patient field of the id; equals the split's test_patients",
    ),
    # `13466_31726_A_3_5_prostate_00000_00000`: donors (11 in test) live in
    # the HF parquet only; the source image (66 in test) nests in one donor
    # and is the coarsest clean grouping (HPA slide ids straddle splits).
    "ftu_256_mpp1_hpa": UnitRecipe(
        "image (donor not recorded)",
        _ftu_image,
        "source image of the tile; donor ids are not committed",
        verified=False,
    ),
    # `157_00000_00000`: 47 test frames in 5 acquisition blocks. The four
    # cases appear in every split, so the blocks are not independent of the
    # training data or of each other.
    "lynsec_256_20X": UnitRecipe(
        "acquisition block (cases shared across splits)",
        _lynsec_block,
        "frame number // 12; the 4 cases appear in every split",
        verified=False,
    ),
    # `Bladder_38000_38000_0_2_00000_00000` = `{organ}_{x}_{y}_...`: 31 test
    # source regions (the Hub mirror's ids). No slide
    # or patient id exists; all regions come from two slides, so the
    # regions are not independent draws.
    "deepliif_256_20X": UnitRecipe(
        "source region (all from two slides)",
        _match(r"^([A-Za-z0-9-]+)_(\d+)_(\d+)_.*_\d{5}_\d{5}$", "deepliif"),
        "organ_x_y region prefix of the id; no slide or patient id, and "
        "every region comes from two slides",
        verified=False,
    ),
    # `11_0_00000_00000`: 451 frames = 11 crops/flips of 41 base images.
    # Neither the slide nor the patient of a base image is recorded.
    "deepliif_bc_256_20X": UnitRecipe(
        "base image (patient not recorded)",
        _deepliif_bc_image,
        "base_image_id of the frame; slide and patient not recorded",
        verified=False,
    ),
    # `1690`: tile numbers; the case (4 in test) is in upstream
    # metadata/{id}.json only, which is not committed (supply a unit map).
    "endonuke": _fallback("case only in uncommitted upstream metadata"),
    # `patient1_nuclei_roi1_00000_00000`: 10 test patients, 32 ROIs; the
    # prefix reproduces the paper's patient counts with no split overlap.
    "rumc_nuclei": UnitRecipe(
        "patient",
        _match(r"^(patient\d+)_", "rumc_nuclei"),
        "patientN prefix of the id",
    ),
    "rumc_pdl1": UnitRecipe(
        "patient",
        _match(r"^(patient\d+)_", "rumc_pdl1"),
        "patientN prefix of the id",
    ),
    # `GC_16_00000_00000`: 20 test ROIs, one per WSI, 64 tiles each.
    "pan_tumor_tlymph": UnitRecipe(
        "ROI (= slide)",
        _pan_tumor_roi,
        "ROI id of the tile; patient ids are not released",
        verified=False,
    ),
    # `sub-02_ses-01_003625_005075`: 5 test patients (one slide each),
    # equal to the split's `test_patients`.
    "precise_256_20X": UnitRecipe(
        "patient",
        _match(r"^(sub-[^_]+)_ses-[^_]+_\d+_\d+$", "precise"),
        "sub-XX field of the id; equals the split's test_patients",
    ),
    # `Breast__case_0001_region_0_patch_0_O`: `{subset}__{case}_region_...`
    # by construction (the Hub mirror's ids); case
    # numbers restart in every subset, so the unit is subset + case. 24
    # test cases (10 Breast, 7 LNET, 7 GNET), the split's `balance.test`.
    # The release carries no patient id; its paper says the folds are
    # split across patients, which supports case = patient without
    # establishing it per case.
    "patherea": UnitRecipe(
        "case (one patient per case assumed; patient ids not released)",
        _match(
            r"^(Breast|LNET|GNET)__(case_\d+)_region_\d+_patch_\d+_", "patherea"
        ),
        "subset and case fields of the id; equals the split's case counts",
        verified=False,
    ),
}


def unit_recipe(column: str) -> UnitRecipe:
    """The column's recipe; an unlisted column resamples samples, marked."""
    recipe = RESAMPLING_UNITS.get(column)
    if recipe is None:
        return _fallback(f"no unit recipe for {column!r}")
    return recipe


def unit_map_recipe(path: Path | str, name: str) -> UnitRecipe:
    """A recipe from a `sample_id,unit` CSV, for a column whose unit lives
    in metadata that is not committed (endonuke's cases, say). A sample
    the map lacks is an error, not a unit of its own.
    """
    with open(path, newline="") as f:
        mapping = {row["sample_id"]: row["unit"] for row in csv.DictReader(f)}

    def unit_of(sample_id: str) -> str:
        if sample_id not in mapping:
            raise ValueError(f"{path}: no unit for sample_id {sample_id!r}.")
        return mapping[sample_id]

    return UnitRecipe(name, unit_of, f"unit map {path}")
