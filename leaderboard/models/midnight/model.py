"""Midnight (kaiko-ai/midnight): a transformers DINOv2 ViT-g/14."""

from dotenv import load_dotenv

from leaderboard.models.backbone import HFViT

#: What `make setup` checks access to and downloads.
HF_REPO = "kaiko-ai/midnight"


def build() -> HFViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before transformers reads the Hub cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    from transformers import AutoModel

    return HFViT(AutoModel.from_pretrained(HF_REPO))
