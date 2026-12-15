from .generate_precise_256_20x import generate_precise_256_20x

# PRECISE, HMWCK-AMACR (IHC) half only: 4-class tissue segmentation of
# prostate needle biopsies, patient-level 5-fold CV plus a fixed 5-patient
# test set (`data/in/precise_256_20X/splits.json`).
PRECISE_256_20X_ENTRY = {
    "generate_fn": generate_precise_256_20x,
}
