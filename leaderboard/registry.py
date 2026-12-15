"""The benchmark's dataset and model registry: `DATASETS` x `MODELS` is its
pair matrix, and `DATASETS` the datasets `leaderboard.benchmark` runs by
default and the rank denominator.

The registry is narrower than what the code can load, every dataset entry in
`leaderboard.datasets.DATASETS` and every model entry in
`leaderboard.models.MODELS`: it leaves out the external-only test sets
(scored through their primary dataset), the HER2 scanner cohorts and the
test fixture model `tiny_backbone`.
"""

from pathlib import Path

import yaml

DATASETS: tuple[str, ...] = (
    "mihic",
    "her2_ihc_40x",
    "lysto_256",
    "adel",
    "cish",
    # The IHC-only carve of the FTU cohort: online segmentation on 5,360 of
    # its tiles.
    "ftu_256_mpp1_hpa",
    "lynsec_256_20X",
    "deepliif_256_20X",
    "endonuke",
    "rumc_nuclei",
    "impress_her2_pcr",
    "rumc_pdl1",
    "pan_tumor_tlymph",
    "patherea",
    "msk_lung_pdl1",
    "hancock",
    "dlbcl_bcl2",
    "precise_256_20X",
)


class _Loader(yaml.SafeLoader):
    """Reads the `!path` and `!output` tags as plain strings."""


_Loader.add_multi_constructor("!", lambda loader, _tag, node: node.value)
with open(Path(__file__).parent / "configs" / "master.yaml") as _f:
    _MASTER: dict = yaml.load(_f, Loader=_Loader) or {}

#: The `master.yaml` blocks whose configs are under `models/`, in the file's
#: order.
MODELS: tuple[str, ...] = tuple(
    key
    for key, block in _MASTER.items()
    if isinstance(block, dict)
    and any(str(c).startswith("models/") for c in block.get("configs") or ())
    and key != "tiny_backbone"  # the test fixture, never benchmarked
)
