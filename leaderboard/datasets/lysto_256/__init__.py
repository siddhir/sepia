from .generate_lysto_256 import enrich_lysto_256_config, generate_lysto_256

LYSTO_256_ENTRY = {
    "extraction_mode": "image",  # offline: extract per-tile features, then train MLPHead.
    "image_key": "image",
    "generate_fn": generate_lysto_256,
    "enrich_config_fn": enrich_lysto_256_config,
}
