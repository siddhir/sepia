# Adding a model

A _model_ here is a **frozen backbone**. The benchmark extracts its features before training (offline)
or on-the-fly for the dense tasks (online), then trains only
small task heads on top. Adding your model takes five edits, described below;
an agent can make them with the [add-model skill](../.claude/skills/add-model/SKILL.md).

`<key>` is the model's key: lower case, digits and underscores
(`phikon_v2`, `kaiko_vit_b8`). It names the model's folder, its client
config and its entries.

## 1. Create the model file

`leaderboard/models/<key>/model.py` holds the model's Hub repository and a
`build()` that returns a `Backbone` (`leaderboard/models/backbone.py`) on
the CPU, with its weights.

### Option 1: a timm ViT (UNI)

`leaderboard/models/uni/model.py`:

```python
"""UNI (MahmoodLab/UNI): a timm ViT-L/16."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to and downloads.
HF_REPO = "MahmoodLab/UNI"


def build() -> TimmViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before timm reads the Hub cache path: .env carries HF_TOKEN, HF_HOME.
    load_dotenv()
    import timm

    return TimmViT(
        timm.create_model(
            f"hf-hub:{HF_REPO}",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )
    )
```

### Option 2: a transformers DINOv2 model (Phikon-v2)

`leaderboard/models/phikon_v2/model.py`, a DINOv2 model loaded with
`AutoModel` from transformers:

```python
"""Phikon-v2 (owkin/phikon-v2): a transformers DINOv2 ViT-L/16."""

from dotenv import load_dotenv

from leaderboard.models.backbone import HFViT

#: What `make setup` checks access to and downloads.
HF_REPO = "owkin/phikon-v2"


def build() -> HFViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before transformers reads the Hub cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    from transformers import AutoModel

    return HFViT(AutoModel.from_pretrained(HF_REPO))
```

A repository that ships its own model code (Hibou-L, `histai/hibou-L`) is
loaded the same way, with `AutoModel.from_pretrained(HF_REPO,
trust_remote_code=True)`.

In every file:

- **`load_dotenv()` comes first** and reads `.env`'s `HF_TOKEN` and `HF_HOME`.
- **The constructor's arguments are the model card's**: `init_values`, the
  MLP layer (`timm.layers.SwiGLUPacked` with `torch.nn.SiLU` for the SwiGLU
  models), `patch_size` where the architecture name says another.
  `dynamic_img_size=True` lets a timm ViT interpolate its position
  embeddings; a transformers `ViTModel` takes
  `interpolate_pos_encoding=True` for any size but 224 px.

### Option 3: a custom model (RudolfV-2)

A model whose forward does not fit `TimmViT` or `HFViT` gets its own
class. RudolfV-2's forward takes no `output_hidden_states`, so its class
captures the blocks with hooks:

```python
HF_REPO = "Aignostics/RudolfV-2"


class RudolfV2(HFViT):
    """Block outputs captured by forward hooks: the remote forward takes no
    `output_hidden_states`. `model.model.blocks[i]` returns `(tokens, grid)`.
    """

    def __init__(self, model):
        # Not HFViT's: RudolfConfig names the width `embed_dim`, not
        # `hidden_size`.
        Backbone.__init__(self)
        self.model = model
        self.patch_size = int(model.config.patch_size)
        self.dense_dim = int(model.config.embed_dim)
        self.num_prefix_tokens = 1 + int(model.config.num_register_tokens)
        self.interpolate_pos_encoding = False

    def block_tokens(self, x, indices):
        blocks = self.model.model.blocks
        captured = {}

        def _capture(i):
            def hook(_module, _inputs, output):
                captured[i] = output[0] if isinstance(output, tuple) else output

            return hook

        handles = [blocks[i].register_forward_hook(_capture(i)) for i in indices]
        try:
            with torch.no_grad():
                self.model(pixel_values=x)
        finally:
            for handle in handles:
                handle.remove()
        return [captured[i][:, self.num_prefix_tokens :] for i in indices]


def build() -> RudolfV2:
    load_dotenv()
    from transformers import AutoModel

    return RudolfV2(AutoModel.from_pretrained(HF_REPO, trust_remote_code=True))
```


## 2. Declare the model

In `leaderboard/models/__init__.py`, two lines to add:

```python
from .<key> import model as <key>
```

and, in `MODELS`:

```python
MODELS = {
  ...,
  "<key>": <key>.build,
}
```

## 3. Update the client config

Copy the configuration of the closest model already implemented in `leaderboard/configs/models/<closest model>_client.yaml` (same kind,
same width) and change what differs. The keys that matter:

```yaml
dataset:
  model_transform:
    source: sepia.transforms.base
    type: Compose
    transforms:
      - source: sepia.transforms.structural
        type: ResizeToPatchGrid
        patch_size: 16        # read from the checkpoint
        optimal_size: 224     # the documented input size; overwritten
      - source: sepia.transforms.photometric
        type: Normalize
        mean: [ 0.485, 0.456, 0.406 ]  # the model card's constants
        std: [ 0.229, 0.224, 0.225 ]

extract:
  extract_mode: "cls"  # "cls" -> D | "concat" -> 2D (CLS + mean of the patch tokens)

head:
  in_features: 1024                        # D, or 2D under "concat"
  layer_indices: [ 5, 11, 17, 23 ]         # ViT Adapter: four evenly spaced blocks
  encoder_channels: [ 96, 192, 384, 768 ]  # UNet decoder
  decoder_channels: [ 192, 384, 768 ]      # UNet decoder
```

- **`extract_mode`** is `cls` unless the model card builds its embedding
  otherwise (`midnight`, `virchow` and `virchow2` use `concat`).
- **`in_features`** is D under `cls`, 2D under `concat`: the tile heads'
  input. The dense path's adapter takes the backbone's own per-token width
  (`dense_dim`), whatever the mode.
- **`layer_indices`**: `[2, 5, 8, 11]` for 12 blocks, `[5, 11, 17, 23]` for
  24, `[7, 15, 23, 31]` for 32, `[9, 19, 29, 39]` for 40.
- **`ResizeToPatchGrid`** sets the read size: the dataset's
  `tile_target_size`, floored to a multiple of the model's `patch_size`. A
  256 px cohort is read at 256 px by a patch-16 or patch-8 model and at
  252 px by a patch-14 one (`tests/leaderboard/test_constant_mpp.py` bounds
  the spread). `optimal_size` only records the encoder's documented input
  size: the benchmark overwrites it
  (`leaderboard/benchmark.py:_apply_tile_target_size`). Leave
  `allow_upsample` off (the same test refuses it): a fixed-size backbone
  takes the floored size through its model file (`dynamic_img_size=True`,
  or a resampled position table as OMNI's).

## 4. Update master configurations

Add the model's block to `leaderboard/configs/master.yaml`:

```yaml
<key>:
  configs:
    - !path models/<key>_client.yaml
```

then regenerate the synthetic master:

```bash
uv run python -m leaderboard.configs.build_master_fake
```

`leaderboard/registry.py` reads every block whose configs are under
`models/` into the model registry, `MODELS`, and the benchmark's pairs are
`MODELS` x `DATASETS`: a model without a block is never benchmarked.

## 5. Add documentation

Add the model to `docs/leaderboard/content/model_facts.yaml`: the display
name, `access` (`public`: downloadable without a request; `gated`: after a
Hub access request; `internal`: not publicly downloadable), organisation,
architecture (the family, `ViT-L/16`) and its details, the pre-training
method (`method`, as the paper or card names it, else `not stated`), parameters,
pretraining corpus and stains (H&E, IHC or both), with the sources and the
quoted evidence. The board shows the display name, the access, the
architecture and the stain domain; the Models page every field.

Then count its forward FLOPs per tile, on a GPU node once the weights are
cached (step 6's `setup_repo models`), for the Models page's GFLOPs/tile
column:

```bash
uv run python -m scripts.count_flops <key>
```

It adds the model's entry to `docs/leaderboard/content/model_flops.yaml`
and keeps the others. Last, `uv run python -m scripts.build_readme --write`
updates the README's model count and provider list.


## 6. Check it

With every extra the benchmark needs installed (`make install-bench`):

```bash
# Seconds, no weights: config layering, head shapes, transform.
uv run python -m scripts.smoke_all configs --models <key>

# Checks your Hub access and caches the weights.
uv run python -m scripts.setup_repo models --models <key>

# Loads the weights on CPU: patch size and grid against the client config,
# the transform's float32-in-[0, 1], both tile and dense encoders.
uv run python -m scripts.smoke_all models --models <key>

# The five places agree; the model file builds (see below).
uv run pytest tests/scripts/test_setup_models.py tests/leaderboard -q
uv run pre-commit run --all-files

# One real pair on a cheap entry (endonuke needs its dataset downloaded).
uv run python leaderboard/benchmark.py --dataset endonuke --model <key>
```

`tests/leaderboard/models/test_model_files.py` builds every model file
against a fake Hub. A model loaded with `trust_remote_code=True` goes into
its `REMOTE_CODE`; a custom class may also need a fake in
`_fake_automodel` with the attributes it reads (OMNI's serves every size).

## 7. Update the leaderboard

To put your model on the leaderboard, see [Contributing](../CONTRIBUTING.md).
