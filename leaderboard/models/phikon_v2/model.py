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
