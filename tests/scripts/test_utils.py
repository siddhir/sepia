import hashlib
import json
from pathlib import Path

import pytest


class TestCommittedManifestsArePinned:
    """These manifests must never be regenerated -- models were trained against
    them, so a reshuffle silently invalidates every published number.
    """

    EXPECTED = {
        "adel": "ad391ee042c665fb7d34697d8e1d448105c94c4a3464b4c807ff5a3882dcc1d4",
        "msk_lung_pdl1": "5ea9c7f9d9293e7867ba54e3180954b4eb5d78556afd257c45828df78e194aeb",
    }

    @pytest.mark.parametrize("dataset", sorted(EXPECTED))
    def test_manifest_digest_unchanged(self, dataset: str):
        path = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "in"
            / dataset
            / "splits.json"
        )
        manifest = json.loads(path.read_text())
        payload = {
            "k_folds": manifest.get("k_folds"),
            "fixed_splits": manifest.get("fixed_splits"),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert digest == self.EXPECTED[dataset], (
            f"{dataset}/splits.json changed -- folds must never be regenerated"
        )
