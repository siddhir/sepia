from .generate_her2_ihc_40x import (
    enrich_her2_ihc_40x_config,
    generate_her2_ihc_40x,
)

HER2_IHC_40X_ENTRY = {
    "extraction_mode": "image",
    "image_key": "image",
    "generate_fn": generate_her2_ihc_40x,
    "enrich_config_fn": enrich_her2_ihc_40x_config,
}
