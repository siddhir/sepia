"""Check Hub access and cache the weights of every model in `MODELS`.

The models are `leaderboard.models.MODELS`, in its order; each one's
repository is its model file's `HF_REPO`, read without building anything
(the model files import timm, transformers and the Hub client only inside
`build()`). A model that fetches bare files (`HF_FILES`, gpfm's
checkpoint) has those files downloaded; any other has its whole
repository, so remote code is cached with the weights. Both at the
repository's current head: nothing is pinned, and weights that change
upstream under the same name are downloaded as they are. `tiny_backbone`,
the test fixture, has no repository and is skipped.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

from dotenv import load_dotenv

# Before huggingface_hub reads HF_HOME and HF_HUB_CACHE, once, at import:
# .env's cache, not the default one, is where the weights must land.
load_dotenv()

from huggingface_hub import (  # noqa: E402
    HfApi,
    hf_hub_download,
    snapshot_download,
)
from huggingface_hub.utils import (  # noqa: E402
    GatedRepoError,
    RepositoryNotFoundError,
)


@dataclass(frozen=True)
class ModelSpec:
    """One model's Hub repository, read with `HF_TOKEN`, and the files to
    fetch from it (None: the whole repository).
    """

    name: str
    repo_id: str
    files: tuple[str, ...] | None = None


def model_specs() -> list[ModelSpec]:
    """One `ModelSpec` per `MODELS` key but `tiny_backbone`, in `MODELS`
    order, from each model file's `HF_REPO` and `HF_FILES`.
    """
    from leaderboard.models import MODELS

    specs = []
    for name, build in MODELS.items():
        if name == "tiny_backbone":  # the test fixture: no Hub repository
            continue
        module = sys.modules[build.__module__]
        files = getattr(module, "HF_FILES", None)
        specs.append(
            ModelSpec(name, module.HF_REPO, tuple(files) if files else None)
        )
    return specs


@dataclass
class AccessResult:
    """Outcome of checking one model's HuggingFace access."""

    name: str
    repo_id: str
    status: str
    detail: str = ""


def check_model_access(
    spec: ModelSpec,
    api: HfApi | None = None,
    snapshot_download_fn: Callable[..., str] = snapshot_download,
    hf_hub_download_fn: Callable[..., str] = hf_hub_download,
) -> AccessResult:
    """Check Hub access and cache the weights, reporting failures as statuses.

    Access alone is insufficient: offline compute nodes need the files
    locally.
    """
    api = api or HfApi()
    token = os.environ.get("HF_TOKEN")
    if not token:
        return AccessResult(
            spec.name,
            spec.repo_id,
            "no_token",
            "No HF_TOKEN set in the environment.",
        )
    try:
        api.model_info(spec.repo_id, token=token)
    except GatedRepoError:
        return AccessResult(
            spec.name,
            spec.repo_id,
            "gated_denied",
            f"Request access at https://huggingface.co/{spec.repo_id}",
        )
    except RepositoryNotFoundError:
        return AccessResult(
            spec.name, spec.repo_id, "not_found", "Repo not found or private."
        )
    except Exception as e:  # noqa: BLE001 -- report any HF API error, don't crash setup
        return AccessResult(spec.name, spec.repo_id, "error", str(e))

    try:
        if spec.files:
            for filename in spec.files:
                hf_hub_download_fn(spec.repo_id, filename=filename, token=token)
        else:
            snapshot_download_fn(spec.repo_id, token=token)
    except Exception as e:  # noqa: BLE001 -- report, don't crash the rest of setup
        return AccessResult(
            spec.name,
            spec.repo_id,
            "weights_download_failed",
            f"Access ok but failed to cache weights locally: {e}",
        )

    return AccessResult(spec.name, spec.repo_id, "accessible")


def check_all_models(
    only: list[str] | None = None,
    api: HfApi | None = None,
    specs: list[ModelSpec] | None = None,
    snapshot_download_fn: Callable[..., str] = snapshot_download,
    hf_hub_download_fn: Callable[..., str] = hf_hub_download,
) -> list[AccessResult]:
    """Cache weights and return access statuses for specs selected by `only`."""
    specs = specs if specs is not None else model_specs()
    selected = [s for s in specs if only is None or s.name in only]
    return [
        check_model_access(s, api, snapshot_download_fn, hf_hub_download_fn)
        for s in selected
    ]
