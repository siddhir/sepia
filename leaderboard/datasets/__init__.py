"""Every dataset entry the leaderboard can load, by key (`DATASETS`).

The dataset registry, `leaderboard.registry.DATASETS`, is the subset the
benchmark trains on.
"""

from typing import Any

from .adel import ADEL_ENTRY
from .cish import CISH_ENTRY
from .deepliif_256_20X import DEEPLIIF_256_20X_ENTRY
from .deepliif_bc_256_20X import DEEPLIIF_BC_256_20X_ENTRY
from .dlbcl_morph import DLBCL_BCL2_ENTRY
from .endonuke import ENDONUKE_ENTRY
from .ftu_256_mpp1_hpa import FTU_256_MPP1_HPA_ENTRY
from .hancock import HANCOCK_ENTRY
from .her2_ihc_40x import HER2_IHC_40X_ENTRY
from .her2_scanner import HER2_SCANNER_ENTRY
from .her2match import HER2MATCH_ENTRY
from .impress_her2 import IMPRESS_HER2_PCR_ENTRY
from .lynsec_256_20X import LYNSEC_256_20X_ENTRY
from .lysto_256 import LYSTO_256_ENTRY
from .mihic import MIHIC_ENTRY
from .msk_lung_pdl1 import MSK_LUNG_PDL1_ENTRY
from .pan_tumor_tlymph import PAN_TUMOR_TLYMPH_ENTRY
from .patherea import PATHEREA_ENTRY
from .precise_256_20X import PRECISE_256_20X_ENTRY
from .rumc_nuclei import RUMC_NUCLEI_ENTRY
from .rumc_pdl1 import RUMC_PDL1_ENTRY

DATASETS: dict[str, dict[str, Any]] = {
    "adel": ADEL_ENTRY,
    "cish": CISH_ENTRY,
    "deepliif_256_20X": DEEPLIIF_256_20X_ENTRY,
    "deepliif_bc_256_20X": DEEPLIIF_BC_256_20X_ENTRY,
    "dlbcl_bcl2": DLBCL_BCL2_ENTRY,
    "endonuke": ENDONUKE_ENTRY,
    "ftu_256_mpp1_hpa": FTU_256_MPP1_HPA_ENTRY,
    "hancock": HANCOCK_ENTRY,
    "her2_ihc_40x": HER2_IHC_40X_ENTRY,
    "her2match": HER2MATCH_ENTRY,
    "her2_scanner_gt450": HER2_SCANNER_ENTRY,
    "her2_scanner_at2": HER2_SCANNER_ENTRY,
    "impress_her2_pcr": IMPRESS_HER2_PCR_ENTRY,
    "lynsec_256_20X": LYNSEC_256_20X_ENTRY,
    "lysto_256": LYSTO_256_ENTRY,
    "mihic": MIHIC_ENTRY,
    "msk_lung_pdl1": MSK_LUNG_PDL1_ENTRY,
    "pan_tumor_tlymph": PAN_TUMOR_TLYMPH_ENTRY,
    "patherea": PATHEREA_ENTRY,
    "precise_256_20X": PRECISE_256_20X_ENTRY,
    "rumc_nuclei": RUMC_NUCLEI_ENTRY,
    "rumc_pdl1": RUMC_PDL1_ENTRY,
}
