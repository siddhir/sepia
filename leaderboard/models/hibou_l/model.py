"""Hibou-L (histai/hibou-L): a transformers DINOv2 ViT-L/14 reg4. Gated."""

from dotenv import load_dotenv

from leaderboard.models.backbone import HFViT

#: What `make setup` checks access to and downloads. Capital L: the local
#: Hub cache is case-sensitive.
HF_REPO = "histai/hibou-L"


def build() -> HFViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before transformers reads the Hub cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    from transformers import AutoModel

    return HFViT(AutoModel.from_pretrained(HF_REPO, trust_remote_code=True))
