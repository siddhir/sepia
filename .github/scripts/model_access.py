"""Print `run` when CI can run model KEY, else the reason it cannot.

An ungated public Hub repo runs without a token. A gated or private one runs
only when `check_model_access` (which also caches the weights) reports it
accessible with the HF_TOKEN in the environment. The repository is the model
file's `HF_REPO` (`scripts.setup.models.model_specs`); whether it is gated
is asked of the Hub, since the board's access value is not the Hub's gate.
"""

import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repo root
from scripts.setup.models import check_model_access, model_specs  # noqa: E402


def main(key: str) -> str:
    spec = {m.name: m for m in model_specs()}.get(key)
    if spec is None:
        return (
            "run"  # no Hub spec (e.g. a local test model): let the run decide
        )
    try:
        info = HfApi().model_info(spec.repo_id)
        open_repo = not info.gated and not info.private
    except Exception:  # noqa: BLE001 -- unknown means: check with the token
        open_repo = False
    if open_repo:
        return "run"
    status = check_model_access(spec).status
    return (
        "run"
        if status == "accessible"
        else f"Hub access is '{status}' with this token"
    )


if __name__ == "__main__":
    print(main(sys.argv[1]))
