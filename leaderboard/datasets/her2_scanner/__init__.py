from .generate_her2_scanner import generate_her2_scanner

HER2_SCANNER_ENTRY = {
    "extraction_mode": "slide",
    "image_key": "image",
    "generate_fn": generate_her2_scanner,
    # Features come from the tile set's embedding cache (`tile_cache.py`).
    "tile_cache": True,
}
