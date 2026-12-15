from .generate_ftu_256_mpp1_hpa import generate_ftu_256_mpp1_hpa

# The 370 HPA images (38 donors, 5,360 tiles) of the FTU download, carved
# donor-level and organ-stratified (`data/in/ftu_256_mpp1_hpa/splits.json`).
FTU_256_MPP1_HPA_ENTRY = {
    "generate_fn": generate_ftu_256_mpp1_hpa,
}
