"""GenBio-PathFM (genbio-ai/genbio-pathfm): one ViT-g/16 run on the R, G and
B channels as three single-channel images, in transformers remote code.
"""

import torch
from dotenv import load_dotenv

from leaderboard.models.backbone import Backbone

#: What `make setup` checks access to and downloads.
HF_REPO = "genbio-ai/genbio-pathfm"


class PathFM(Backbone):
    """The remote `GenBioPathFMModel` (`model`).

    Internally it reshapes `[B, 3, H, W]` to `[B*3, 1, H, W]` and runs a
    single shared ViT backbone once, with the R/G/B images stacked in the
    batch dimension; the three per-channel outputs are concatenated along
    the feature axis, 3 x 1536 = 4608-d. `embedding` is
    `forward_with_patches`: the CLS (4608-d) under "cls", the CLS beside
    the mean of the patch tokens (9216-d) under "concat".

    The model has no `output_hidden_states`: `block_tokens` hooks
    `model.backbone.blocks[i]`, whose output is `[B*3, N, 1536]`, merges the
    three channels into `[B, N, 4608]` in the final output's layout and
    drops the CLS and the storage tokens in front of the patches.

    No `dynamic_img_size` / `interpolate_pos_encoding` flag exists for this
    model, and none is needed: its remote code computes RoPE position
    embeddings from each input's patch grid (`RopePositionEmbedding.forward`
    and `_encode` in modeling_genbio_pathfm.py), with no absolute table to
    resize, and its PatchEmbed has no fixed-size assert.
    """

    #: The PatchEmbed kernel size, hard-coded in the model config.
    patch_size = 16
    #: R, G and B, processed as separate single-channel images.
    _N_CHANNELS = 3

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.dense_dim = self._N_CHANNELS * int(model.config.embed_dim)
        self.num_prefix_tokens = 1 + int(model.config.n_storage_tokens)

    def embedding(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        cls, patches = self.model.forward_with_patches(x)
        if mode == "concat":
            return torch.cat([cls, patches.mean(1)], dim=-1)
        return cls

    def block_tokens(
        self, x: torch.Tensor, indices: list[int]
    ) -> list[torch.Tensor]:
        b, _, h_in, w_in = x.shape
        blocks = self.model.backbone.blocks
        captured: dict[int, torch.Tensor] = {}

        def _capture(i: int):
            def hook(_module, _inputs, output):
                captured[i] = output

            return hook

        handles = [
            blocks[i].register_forward_hook(_capture(i)) for i in indices
        ]
        try:
            with torch.no_grad():
                self.model._encode(x.view(b * self._N_CHANNELS, 1, h_in, w_in))
        finally:
            for handle in handles:
                handle.remove()
        out = []
        for i in indices:
            raw = captured[i]  # [B*3, N, 1536]
            n, d = raw.shape[1], raw.shape[2]
            # [B*3, N, D] -> [B, 3, N, D] -> [B, N, 3, D] -> [B, N, 3D=4608]
            merged = (
                raw.view(b, self._N_CHANNELS, n, d)
                .permute(0, 2, 1, 3)
                .reshape(b, n, self._N_CHANNELS * d)
            )
            out.append(merged[:, self.num_prefix_tokens :])
        return out


def build() -> PathFM:
    """The backbone, on the CPU, with its Hub weights."""
    # Before transformers reads the Hub cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    from transformers import AutoModel

    return PathFM(AutoModel.from_pretrained(HF_REPO, trust_remote_code=True))
