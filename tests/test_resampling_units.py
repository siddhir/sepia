"""One toy sample-id list per column: the unit each recipe recovers.

The ids are verbatim formats from the committed split manifests
(`data/in/*/splits*.json`), except mihic's, which are the path ids its
generator writes (the committed metadata.csv holds bare stems); see
`sepia/analysis/units.py` for where each unit comes from.
"""

import pytest

from leaderboard.registry import DATASETS
from sepia.analysis.units import (
    FALLBACK_UNIT,
    RESAMPLING_UNITS,
    strip_tile_suffix,
    unit_map_recipe,
    unit_recipe,
)

#: column -> ([sample ids], [expected unit per id]).
CASES = {
    # `generate_mihic.step2_generate_metadata` keys a sample by its path;
    # one core's tiles sit under several class folders.
    "mihic": (
        [
            "test/Immune cells/0009-CD20-12-11",
            "test/Stroma/0009-CD20-12-40",
            "test/Tumor/0009-D2-40-50-60",
        ],
        ["0009_CD20_12", "0009_CD20_12", "0009_D2-40_50"],
    ),
    "her2_ihc_40x": (
        ["test_data_wsi/class_3+/her2-3+-score_test_375"],
        ["test_data_wsi/class_3+/her2-3+-score_test_375"],
    ),
    "lysto_256": (
        ["prostate_8_01234", "prostate_8_01300", "prostate_10_00007"],
        ["prostate_8", "prostate_8", "prostate_10"],
    ),
    "adel": (["HER2_001", "HER2_003"], ["HER2_001", "HER2_003"]),
    "her2match": (["001", "028"], ["001", "028"]),
    "her2_scanner_gt450": (
        ["a3f09c12_d0", "a3f09c12_d9"],
        ["a3f09c12", "a3f09c12"],
    ),
    "her2_scanner_at2": (["e07b51d4_d3"], ["e07b51d4"]),
    "impress_her2_pcr": (["063", "068"], ["063", "068"]),
    "msk_lung_pdl1": (["2215102"], ["2215102"]),
    "hancock": (["218", "142"], ["218", "142"]),
    "dlbcl_bcl2": (["13901", "26811"], ["13901", "26811"]),
    "cish": (
        [
            "CD44_A043-4_01280_00000",
            "HER2_A043-2_00000_00256",
            "CD44_A005-1_00000_00000",
        ],
        ["A043", "A043", "A005"],
    ),
    "ftu_256_mpp1_hpa": (
        [
            "13466_31726_A_3_5_prostate_00000_00000",
            "13466_31726_A_3_5_prostate_00256_00000",
        ],
        ["13466_31726_A_3_5_prostate"] * 2,
    ),
    "lynsec_256_20X": (
        ["157_00000_00000", "167_00000_00000", "168_00000_00000"],
        ["block13", "block13", "block14"],
    ),
    "deepliif_256_20X": (
        [
            "Bladder_38000_38000_0_2_00000_00000",
            "Bladder_38000_38000_1_0_00000_00000",
            "Lung_2000_4000_0_0_00256_00000",
        ],
        ["Bladder_38000_38000", "Bladder_38000_38000", "Lung_2000_4000"],
    ),
    "deepliif_bc_256_20X": (
        [
            "11_00000_00000",
            "11_0_00000_00000",
            "11_9_00000_00000",
            "17_3_00000_00000",
        ],
        ["11", "11", "11", "17"],
    ),
    "endonuke": (["1690", "1740"], ["1690", "1740"]),
    "rumc_nuclei": (
        [
            "patient1_nuclei_roi1_00000_00000",
            "patient1_nuclei_roi2_00000_00000",
            "patient127_nuclei_roi1_00000_00000",
        ],
        ["patient1", "patient1", "patient127"],
    ),
    "rumc_pdl1": (
        ["patient1_pdl1_roi1_00000_00000", "patient128_pdl1_roi3_00256_00000"],
        ["patient1", "patient128"],
    ),
    "pan_tumor_tlymph": (
        ["GC_16_00000_00000", "GC_16_00256_00000", "GC_17_00000_00000"],
        ["GC_16", "GC_16", "GC_17"],
    ),
    "precise_256_20X": (
        [
            "sub-02_ses-01_003625_005075",
            "sub-02_ses-01_003881_005075",
            "sub-09_ses-01_000000_000000",
        ],
        ["sub-02", "sub-02", "sub-09"],
    ),
    # Case numbers restart in every subset, so the subset is part of the
    # unit: Breast case_0001 and GNET case_0001 are two cases.
    "patherea": (
        [
            "Breast__case_0001_region_0_patch_0_O",
            "Breast__case_0001_region_2_patch_17_O",
            "GNET__case_0001_region_0_patch_0_16-H-23265_A2-4-2021-05-10_10",
            "LNET__case_0012_region_1_patch_3_15-H-17109_A10-6_-_2022-03-24_12",
        ],
        [
            "Breast_case_0001",
            "Breast_case_0001",
            "GNET_case_0001",
            "LNET_case_0012",
        ],
    ),
}


def test_every_board_column_has_a_recipe_and_a_case():
    columns = set(DATASETS) | {
        "her2match",
        "deepliif_bc_256_20X",
        "her2_scanner_gt450",
        "her2_scanner_at2",
    }
    assert columns == set(RESAMPLING_UNITS) == set(CASES)


@pytest.mark.parametrize("column", sorted(CASES))
def test_unit_of_toy_ids(column):
    ids, units = CASES[column]
    recipe = unit_recipe(column)
    assert [recipe.unit_of(s) for s in ids] == units


@pytest.mark.parametrize(
    ("column", "bad"),
    [
        ("cish", "CD44_A043_01280_00000"),
        ("precise_256_20X", "sub-02_003625_005075"),
        ("rumc_pdl1", "roi1_00000_00000"),
        ("lynsec_256_20X", "157"),
        ("mihic", "CD20-12-11"),
        ("mihic", "test/Immune cells/CD20-12-11"),
    ],
)
def test_an_unrecognised_id_raises_rather_than_guessing(column, bad):
    with pytest.raises(ValueError):
        unit_recipe(column).unit_of(bad)


def test_mihic_bare_stems_of_the_committed_metadata_resolve():
    # data/out/datasets/mihic/metadata.csv keys samples by bare stems, not
    # path ids.
    recipe = unit_recipe("mihic")
    assert recipe.unit_of("0009-CD20-12-11") == recipe.unit_of(
        "val/Necrosis/0009-CD20-12-11"
    )


def test_an_unknown_column_falls_back_marked():
    recipe = unit_recipe("not_a_column")
    assert recipe.name == FALLBACK_UNIT and not recipe.verified
    assert recipe.unit_of("x") == "x"


def test_strip_tile_suffix():
    assert strip_tile_suffix("11_0_00256_00000") == "11_0"
    with pytest.raises(ValueError):
        strip_tile_suffix("11_0")


def test_unit_map(tmp_path):
    path = tmp_path / "units.csv"
    path.write_text("sample_id,unit\n1690,case10\n1740,case10\n1742,case8\n")
    recipe = unit_map_recipe(path, "case")
    assert [recipe.unit_of(s) for s in ("1690", "1740", "1742")] == [
        "case10",
        "case10",
        "case8",
    ]
    assert recipe.name == "case" and recipe.verified
    with pytest.raises(ValueError, match="no unit"):
        recipe.unit_of("9999")
