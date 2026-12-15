"""
RUMC nuclei point detection (1 class), on PD-L1 IHC.

The IGNITE release's second point-annotated cohort: despite its name the
ROIs are PD-L1-stained, so this is nucleus localisation on IHC, not an H&E
nuclei benchmark. Same parquet schema, preprocessing script
(`--task nuclei_detection`), task and reader (`RumcPointDetectionDataset`)
as `rumc_pdl1`. It differs in two class constants, one class (`nucleus`,
`points_class` all 0, one heatmap channel) and a tighter peak for RUMC's
4 um nucleus hit radius (10 um for tumour cells), and in its config's
measured `task.mpp`: 0.4851 um/px, not 0.478, from a different mix of the
release's scanners.

Provenance, counts and the unused four-reader annotation file: the Hugging
Face dataset card, https://huggingface.co/datasets/wearewaiv/rumc_nuclei.
"""

from sepia.datasets.rumc_pdl1 import RumcPointDetectionDataset

#: Single class: `nucleus`.
NB_CLASSES = 1

#: Peak width in pixels, `hit_radius_px / 3`: a 4 um radius at 0.4851 um/px
#: is 8.2 px.
GAUSSIAN_SIGMA_PX = 2.75

#: The measured maximum is 287 points per tile, so nothing is truncated.
MAX_POINTS = 512


class RumcNucleiDataset(RumcPointDetectionDataset):
    """RUMC nuclei detection: 135 ROIs, 52 patients, 1 class."""

    NB_CLASSES = NB_CLASSES
    GAUSSIAN_SIGMA_PX = GAUSSIAN_SIGMA_PX
    MAX_POINTS = MAX_POINTS
