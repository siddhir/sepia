from .generate_endonuke import generate_endonuke

# No `extraction_mode`: EndoNuke is an online (OnlineModel) task -- images
# are fed straight to the backbone, there is no features.h5 step. Matches
# LYNSEC_256_20X_ENTRY; `leaderboard/benchmark.py` keys off the *absence*
# of the field (`is_online = "extraction_mode" not in ...`).
ENDONUKE_ENTRY = {
    "generate_fn": generate_endonuke,
}
