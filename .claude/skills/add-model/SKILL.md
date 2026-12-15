---
name: add-model
description: Register a new foundation-model backbone in the benchmark. Use
  this whenever someone wants to add, register or onboard a model, or asks why
  a model they added never ran. Registration touches several places, and a
  missing entry can silently leave the model out of the benchmark.
---

# Adding a model

`<key>` is the model's key. `docs/adding_a_model.md` is the step-by-step
version with full snippets; change both together.

## Where to register

| # | Place | If you forget |
|---|---|---|
| 1 | `leaderboard/models/<key>/model.py`: `HF_REPO` (and `HF_FILES` for a bare checkpoint) and `build()` | nothing to load |
| 2 | `leaderboard/models/__init__.py`: `from .<key> import model as <key>` and `"<key>": <key>.build` in `MODELS` | `KeyError` at launch |
| 3 | `leaderboard/configs/models/<key>_client.yaml` | `FileNotFoundError` on the config |
| 4 | `leaderboard/configs/master.yaml`: the block, then `python -m leaderboard.configs.build_master_fake` | no block: **silently never benchmarked**, and the pair cannot be built |
| 5 | `docs/leaderboard/content/model_facts.yaml`: the entry, copied from the closest model (the Models page shows every field), with `access: public/gated/internal` and `method` (as the paper or card names it, else `not stated`) | an unknown stain chip, no display name and no access label on the page; no `method`: `tests/leaderboard/site/test_models_page.py` fails |
| 6 | `docs/leaderboard/content/model_flops.yaml`: `uv run python -m scripts.count_flops <key>` on a CUDA node, weights cached (a CPU count runs too, and comes out lower) | a blank GFLOPs/tile on the Models page |
| 7 | `README.md`: `uv run python -m scripts.build_readme --write` | the README's model count and provider list are stale (`--check` fails) |

**#4 bites.** The benchmark's pair matrix is `MODELS` × `DATASETS`
(`leaderboard/ranking.py:load_manifest_pairs`), and `MODELS` is read from
the `master.yaml` blocks whose configs are under `models/`
(the model registry in `leaderboard/registry.py`): a model without one is loadable and never
benchmarked, with no error. `tests/scripts/test_setup_models.py` asserts
every `MODELS` entry has an `HF_REPO`, a client config, a master block and
an access value (bar `tiny_backbone`). Run `build_master_fake` as a module, never by path (it
may patch another checkout's `master.yaml`).

## The model file

Copy the closest model's `model.py`:

- `build()` calls `load_dotenv()` first and imports timm, transformers or
  the Hub client inside itself, never at the module top: listing the models
  and `make setup` must build nothing, and the Hub client must read
  `.env`'s `HF_HOME`.
- A timm ViT is `TimmViT(timm.create_model(f"hf-hub:{HF_REPO}",
  pretrained=True, ...))`; a transformers model `HFViT(AutoModel
  .from_pretrained(HF_REPO, ...))` (`trust_remote_code=True` when the repo
  ships code; `interpolate_pos_encoding=True` for an HF `ViTModel`).
- **Read the checkpoint, never the name**: the constructor's arguments
  (`init_values`, `patch_size`, the SwiGLU MLP, `dynamic_img_size=True`)
  come from the model card or the checkpoint. Comment each one: an
  uncommented argument is one the next person deletes.
- A model the two classes do not fit gets its own `Backbone` subclass in
  its own file, never a shared helper: RudolfV-2 (block hooks), Mettle
  (refinement head), OMNI-L (teacher tokens),
  CONCH v1.5 (`modes = ("cls",)`, `dense_dim` 1024 over a 768-d pooled
  embedding), GenBio-PathFM (R/G/B as three images). `tiny_backbone` is the
  test fixture, outside the contract.
- `tests/leaderboard/models/test_model_files.py` builds every model file
  against a fake Hub: a `trust_remote_code=True` model goes into its
  `REMOTE_CODE`, and a custom class may need a fake in `_fake_automodel`
  with the attributes it reads. Otherwise the build test fails.
- Nothing is pinned: `make setup` downloads the repo's current head, and
  the feature cache is keyed by the key and a digest of the code, not the
  weights.

## The client config

Copy the closest model's (same kind and width), then:

- `extract.extract_mode`: `cls` (D) unless the card says `concat` (2D,
  CLS + mean patch; `midnight`, `virchow`, `virchow2`). `head.in_features`
  tracks it. The dense adapter takes the backbone's `dense_dim`, never the
  config.
- `Normalize`: the mean and standard deviation the weights were
  pre-trained with, from the original repository, the paper or a reference
  loader, with the source in a comment. A Hub mirror's `pretrained_cfg` can
  list ImageNet's instead, and a wrong pair runs without an error.
- `head.layer_indices`: four evenly spaced blocks ending at the last one
  (`[2, 5, 8, 11]` for 12 blocks, `[5, 11, 17, 23]` for 24,
  `[7, 15, 23, 31]` for 32, `[9, 19, 29, 39]` for 40). Leave
  `encoder_channels` at the value every model shares.
- `ResizeToPatchGrid` (`sepia.transforms.structural`): `patch_size` from the
  checkpoint, `optimal_size` the documented input size (a record only: the
  benchmark reads at the dataset's `tile_target_size`).
- **Never `allow_upsample: true`**: it reads the cohort at another scale for
  one model and `tests/leaderboard/test_constant_mpp.py` fails. Make a
  fixed-size backbone accept the floored size in its model file:
  `dynamic_img_size` (Mettle forces it on its built ViT) or a resampled
  position table (OMNI).
- Model keys only; `tests/leaderboard/test_protocol_config_guards.py`
  refuses protocol keys. The configs name `cuda`: off CUDA, pass
  `--device cpu` or `--device mps` to `leaderboard/benchmark.py` (or export
  `BENCH_DEVICE`) rather than editing them.

## Before you call it done

```bash
make install
.venv/bin/python -m scripts.smoke_all configs --models <key>   # no weights
.venv/bin/python -m scripts.setup_repo models --models <key>   # caches the weights; needs HF_TOKEN
.venv/bin/python -m scripts.smoke_all models --models <key>    # loads weights on CPU
.venv/bin/python -m pytest tests/scripts/test_setup_models.py tests/leaderboard/ -q
.venv/bin/python -m pre_commit run --all-files
.venv/bin/python leaderboard/benchmark.py --config_path leaderboard/configs/master_fake.yaml --dataset mihic --model <key> --device cpu
.venv/bin/python leaderboard/benchmark.py --dataset endonuke --model <key>
```

- `make setup` is not needed to register a model: it downloads every
  dataset and the weights of every model.
- `setup_repo models` wants `HF_TOKEN` in `.env` even for a public model.
  Without one it reports `no_token` in its Status column, caches nothing
  and still exits 0: read the column, not the exit code. `smoke_all models`
  downloads a public model's weights on first use.
- `smoke_all models` pushes a ramp tile through the built transform at the
  tile sizes the benchmark feeds and checks, before `Normalize`, that it is
  `float32` in [0, 1] and not mirrored: a `uint8` wraparound inverts the
  image silently. It reads tiles at `mihic`'s 128 px unless `--tile-dataset`
  names a dataset read at the model's own size.
- Until the model has committed results it is absent from the page, and
  the tests in `tests/leaderboard/page/` expect that. A failure in a file
  you did not touch: run it on an untouched checkout before attributing it
  to the model.
- The last command is one real pair. It needs the dataset
  (`.venv/bin/python -m scripts.setup_repo datasets --datasets endonuke`,
  with `HF_TOKEN` in `.env`) and a GPU, or `--device`.
