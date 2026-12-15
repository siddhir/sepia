"""GPFM (majiabo/GPFM): a bare `GPFM.pth` loaded into a timm DINOv2 ViT-L/14."""

from dotenv import load_dotenv

from leaderboard.models.backbone import TimmViT

#: What `make setup` checks access to; `HF_FILES` are the files it
#: downloads (the repository holds a bare checkpoint, no model config).
HF_REPO = "majiabo/GPFM"
HF_FILES = ("GPFM.pth",)


def build() -> TimmViT:
    """The backbone, on the CPU, with the checkpoint's weights.

    The strict load still matches under `dynamic_img_size=True`: timm keeps
    `pos_embed` at the 224 grid and interpolates at forward time.
    """
    # Before the Hub client reads its cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    import timm
    import torch
    from huggingface_hub import hf_hub_download

    ckpt_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILES[0])
    model = timm.create_model(
        "vit_large_patch14_dinov2.lvd142m",
        pretrained=False,
        img_size=224,
        init_values=1e-5,
        dynamic_img_size=True,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    return TimmViT(model)
