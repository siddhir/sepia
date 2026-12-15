from .generate_mihic import enrich_mihic_config, generate_mihic

MIHIC_ENTRY = {
    "extraction_mode": "image",
    "image_key": "image",
    "generate_fn": generate_mihic,
    "enrich_config_fn": enrich_mihic_config,
}
