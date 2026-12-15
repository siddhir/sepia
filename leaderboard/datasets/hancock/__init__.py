from .generate_hancock import generate_hancock

# 3-year recurrence landmark -- binary WSI-level MIL classification over
# the patient's pooled TMA cores. Uses the 460 patients for whom
# `recurrence_3y_label` is defined.
HANCOCK_ENTRY = {
    "extraction_mode": "slide",
    "image_key": "image",
    "generate_fn": generate_hancock,
}
