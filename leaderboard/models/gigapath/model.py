"""Prov-GigaPath (prov-gigapath/prov-gigapath): a timm ViT-g/14."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to and downloads.
HF_REPO = "prov-gigapath/prov-gigapath"


def build() -> TimmViT:
    """The backbone, on the CPU, with its Hub weights."""
    # Before timm reads the Hub cache path: .env carries HF_TOKEN, HF_HOME.
    load_dotenv()
    import timm

    # `dynamic_img_size=True` interpolates the position embeddings, so a
    # cohort smaller than the pretrained grid is fed at its snapped size.
    return TimmViT(
        timm.create_model(
            f"hf_hub:{HF_REPO}", pretrained=True, dynamic_img_size=True
        )
    )
