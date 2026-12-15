#!/usr/bin/env python3
"""Forward FLOPs per tile for every registered backbone.

Writes ``docs/leaderboard/content/model_flops.yaml``: the Models page
shows it beside the parameter count, and it is the compute axis for
comparing models of different patch sizes, input sides and passes, where
a parameter count misleads.

What is counted:

- **One tile, the way the benchmark feeds it.** Most of the benchmark's
  datasets read tiles at ``tile_target_size: 256``, which
  ``leaderboard/benchmark.py:_apply_tile_target_size`` writes into every
  model's ``ResizeToPatchGrid`` (the client's ``optimal_size`` does not
  bind), so a tile reaches the backbone at 256 snapped down to its patch
  grid: 256 for /16 and /8, 252 for /14. Patch size, register tokens and
  every extra forward (GenBio-PathFM's three single-channel passes) land
  in the count.
- **The frozen tile path**: ``tile_encoder``'s forward under the client
  config's ``extract_mode``, the forward behind the cached features. No
  head, no adapter.
- **FLOPs, not MACs**: a multiply-add counts 2, PyTorch's
  ``torch.utils.flop_counter`` convention.

``FlopCounterMode`` counts the aten ops it knows (matmuls, convolutions,
SDPA). An attention kernel it does not know (a custom op from remote code)
would be silently missing, so every model is checked against the matmul
floor, ``2 * params * tokens``: a ViT's forward costs at least that, and
attention adds to it. A ratio below ``FLOOR_TOLERANCE`` is reported.

Run on a GPU node with the weights in the Hub cache (``make setup``)::

    uv run python -m scripts.count_flops            # every model
    uv run python -m scripts.count_flops uni h0_mini # some models
"""

from __future__ import annotations

import argparse
import gc
import sys
import traceback
from datetime import date
from pathlib import Path

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

# Before anything imports huggingface_hub (scripts/smoke/models.py).
import leaderboard.benchmark  # noqa: F401
from leaderboard.models import MODELS
from leaderboard.models.backbone import tile_encoder
from scripts.smoke.models import (
    build_model_config,
    load_master_config,
    resize_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "docs" / "leaderboard" / "content" / "model_flops.yaml"
#: The tile side the count is taken at, before the model's resize.
TILE_SIDE = 256
#: A dataset read at `TILE_SIDE`: its `tile_target_size` sets the resize,
#: the model's own layers set the rest (`model_transform`, `extract`).
DATASET = "lynsec_256_20X"
#: Measured FLOPs below this fraction of `2 * params * tokens` are flagged
#: as a probable miss of the counter.
FLOOR_TOLERANCE = 0.95

HEADER = """\
# Forward FLOPs per tile, written by scripts/count_flops.py; do not edit.
#
# One 256 px tile through ResizeToPatchGrid as the benchmark runs it (input_side),
# the frozen tile path (tile_encoder, the client config's extract_mode),
# batch 1, counted by torch.utils.flop_counter (a multiply-add is 2 FLOPs).
# tokens: patch tokens + prefix tokens of one forward; forwards: encoder
# passes per tile (GenBio-PathFM runs one per channel). floor_ratio:
# measured / (2 * params * tokens * forwards), about 1 plus the attention
# share; well below 1 would mean an uncounted kernel, except for a
# mixture of experts: OMNI-L's MoE tail runs a subset of its experts
# per token, so its ratio is below 1 by design.
"""


def count(key: str, master: dict, device: str) -> dict:
    """One model's entry."""
    config = build_model_config(master, key, DATASET, device=device)
    spec = resize_spec(config)
    side = spec.expected_side(TILE_SIDE) if spec else TILE_SIDE
    encoder, _ = tile_encoder(key, config)
    backbone = encoder.model
    # Frozen, as in extraction. Also keeps FlopCounterMode's module tracker
    # from registering grad hooks, which CONCH v1.5's tower trips over.
    backbone.requires_grad_(False)
    params = sum(p.numel() for p in backbone.parameters())
    x = torch.randn(1, 3, side, side, device=device)
    with torch.no_grad():
        encoder(x)  # warm-up: lazy init, cached positional tables
        with FlopCounterMode(display=False) as fc:
            encoder(x)
    flops = fc.get_total_flops()
    patch = int(backbone.patch_size)
    tokens = (side // patch) ** 2 + int(backbone.num_prefix_tokens)
    forwards = int(getattr(backbone, "_N_CHANNELS", 1))
    floor = 2 * params * tokens * forwards
    entry = {
        "gflops": round(flops / 1e9, 1),
        "input_side": side,
        "patch_size": patch,
        "tokens": tokens,
        "forwards": forwards,
        "params_m": round(params / 1e6, 1),
        "floor_ratio": round(flops / floor, 3),
        "extract_mode": config["extract"].get("extract_mode", "cls"),
    }
    del encoder, backbone
    gc.collect()
    torch.cuda.empty_cache()
    return entry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", nargs="*", help="model keys (default: all)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    keys = args.models or sorted(k for k in MODELS if k != "tiny_backbone")
    master = load_master_config()
    old = yaml.safe_load(args.out.read_text()) if args.out.exists() else {}
    models = dict((old or {}).get("models") or {})
    failed = []
    for key in keys:
        try:
            e = count(key, master, args.device)
        except Exception:
            traceback.print_exc()
            failed.append(key)
            continue
        models[key] = e
        flag = "  <-- below floor" if e["floor_ratio"] < FLOOR_TOLERANCE else ""
        print(
            f"{key:16s} {e['gflops']:8.1f} GFLOPs  side {e['input_side']:3d}"
            f"  /{e['patch_size']:<2d} {e['tokens']:5d} tok x{e['forwards']}"
            f"  {e['params_m']:7.1f}M  floor x{e['floor_ratio']:.2f}{flag}",
            flush=True,
        )
    body = {
        "tile_side": TILE_SIDE,
        "torch": str(torch.__version__),
        "date": date.today().isoformat(),
        "models": dict(sorted(models.items())),
    }
    args.out.write_text(HEADER + yaml.safe_dump(body, sort_keys=False))
    if failed:
        print("failed: " + ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
