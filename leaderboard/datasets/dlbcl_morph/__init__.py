from .generate_dlbcl_morph import generate_dlbcl_morph

# BCL2 % positive regressed from the patient's BCL2 TMA cores: a WSI-bag
# regression over one bag per patient, as msk_lung_pdl1.
DLBCL_BCL2_ENTRY = {
    "extraction_mode": "slide",
    "image_key": "image",
    "generate_fn": generate_dlbcl_morph,
}
