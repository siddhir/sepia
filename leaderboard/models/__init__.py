"""Every model the benchmark knows, by key: `MODELS[key]` is its `build`.

A model is a folder, `leaderboard/models/<key>/model.py`, whose `build()`
returns a `leaderboard.models.backbone.Backbone` and whose `HF_REPO` (and
`HF_FILES`, where it fetches bare files) names what `make setup` downloads.
The model files import timm, transformers and the Hub client only inside
`build()`, so importing this module builds nothing and downloads nothing.
`tiny_backbone`, the test fixture, is the one entry whose `build` takes the
config (`leaderboard/models/backbone.py`).
"""

from collections.abc import Callable
from typing import Any

from .conch_v1_5 import model as conch_v1_5
from .genbio_pathfm import model as genbio_pathfm
from .gigapath import model as gigapath
from .gpfm import model as gpfm
from .h0_mini import model as h0_mini
from .hibou_l import model as hibou_l
from .hoptimus0 import model as hoptimus0
from .hoptimus1 import model as hoptimus1
from .kaiko_vit_b8 import model as kaiko_vit_b8
from .mettle import model as mettle
from .mettle15 import model as mettle15
from .midnight import model as midnight
from .nemo_open import model as nemo_open
from .omni_l import model as omni_l
from .pathryoshka_b import model as pathryoshka_b
from .phikon_v2 import model as phikon_v2
from .rudolfv2 import model as rudolfv2
from .squall import model as squall
from .stainnet_b import model as stainnet_b
from .tiny_backbone import model as tiny_backbone
from .uni import model as uni
from .uni2h import model as uni2h
from .virchow import model as virchow
from .virchow2 import model as virchow2

MODELS: dict[str, Callable[..., Any]] = {
    "conch_v1_5": conch_v1_5.build,
    "genbio_pathfm": genbio_pathfm.build,
    "gigapath": gigapath.build,
    "gpfm": gpfm.build,
    "h0_mini": h0_mini.build,
    "hibou_l": hibou_l.build,
    "hoptimus0": hoptimus0.build,
    "hoptimus1": hoptimus1.build,
    "kaiko_vit_b8": kaiko_vit_b8.build,
    "midnight": midnight.build,
    "mettle": mettle.build,
    "mettle15": mettle15.build,
    "nemo_open": nemo_open.build,
    "omni_l": omni_l.build,
    "phikon_v2": phikon_v2.build,
    "pathryoshka_b": pathryoshka_b.build,
    "rudolfv2": rudolfv2.build,
    "squall": squall.build,
    "stainnet_b": stainnet_b.build,
    "tiny_backbone": tiny_backbone.build,
    "uni": uni.build,
    "uni2h": uni2h.build,
    "virchow": virchow.build,
    "virchow2": virchow2.build,
}
