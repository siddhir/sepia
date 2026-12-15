from .generate_impress_her2 import generate_impress_her2

# pCR task -- standalone k-fold benchmark over the same tiles/metadata.csv.
IMPRESS_HER2_PCR_ENTRY = {
    "extraction_mode": "slide",
    "image_key": "image",
    "generate_fn": generate_impress_her2,
}
