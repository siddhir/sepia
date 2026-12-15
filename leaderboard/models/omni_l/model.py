"""OMNI-L (sofieneb/omni-large): a ViT-L/14 with ten teacher tokens and a
5-block MoE tail, in transformers remote code.
"""

from collections.abc import Sequence

import torch
from dotenv import load_dotenv

from leaderboard.models.backbone import Backbone

#: What `make setup` checks access to and downloads. Not gated
#: (CC BY-NC 4.0); the snapshot carries `modeling_omni.py`.
HF_REPO = "sofieneb/omni-large"


class Omni(Backbone):
    """OMNI's encoder (`model`, the remote `OmniModel`), run module by
    module.

    OMNI's own forward (`modeling_omni.OmniModel.forward`): patch-embed,
    add the learned 16x16 position table, prepend the ten teacher tokens
    (each with its own position), run the 24 blocks under a structured mask
    (a teacher token sees itself and the patches, a patch sees the patches
    only), apply the final norm, and return the mean of the teacher tokens.
    It takes no `output_hidden_states`. This class runs the same modules in
    the same order.

    With `dynamic_img_size=True` the position table is first resampled to
    the input's patch grid with timm's `resample_abs_pos_embed` (bicubic,
    antialiased), the call timm's own `VisionTransformer._pos_embed` makes
    for a model built with `dynamic_img_size=True`. OMNI's forward adds the
    table as it is, so it raises on any input but 224 px. At 224 px the
    resample returns the table unchanged and the outputs are OMNI's own.
    Nothing else depends on the token count: the mask is built per call
    and the MoE tail routes each token on its own.

    There is no CLS: `embedding` under "cls" is the mean of the normed
    teacher tokens (`model(x)`, the card's embedding); "concat" appends the
    mean of the normed patch tokens. `block_tokens` are the raw block
    outputs (no final norm), teacher tokens dropped.
    """

    def __init__(self, omni: torch.nn.Module, dynamic_img_size: bool = False):
        super().__init__()
        patch = int(omni.config.patch_size)
        side = int(omni.config.img_size) // patch
        if int(omni.pos_embed.shape[1]) != side * side:
            raise ValueError(
                f"OMNI's pos_embed has {int(omni.pos_embed.shape[1])} rows, "
                f"but img_size {omni.config.img_size} / patch {patch} is a "
                f"{side}x{side} grid."
            )
        self.model = omni
        self.dynamic_img_size = bool(dynamic_img_size)
        self.patch_size = patch
        self.dense_dim = int(omni.pos_embed.shape[-1])
        self.num_prefix_tokens = int(omni.teacher_tokens.shape[1])
        self._grid = (side, side)

    def _run_blocks(
        self, x: torch.Tensor, keep: Sequence[int] = ()
    ) -> tuple[torch.Tensor, int, dict[int, torch.Tensor]]:
        """
        OMNI's forward up to the final norm.

        Returns
        -------
        tokens: torch.Tensor
            The last block's output, `(B, M + N, D)`, not yet normed.
        n_teachers: int
            `M`, the number of teacher tokens in front of the `N` patches.
        kept: dict[int, torch.Tensor]
            Block index -> that block's output patch tokens, `(B, N, D)`,
            for each index in `keep`.
        """
        from timm.layers import resample_abs_pos_embed

        omni = self.model
        patches = omni.patch_embed(x)
        pos_embed = omni.pos_embed
        if self.dynamic_img_size:
            pos_embed = resample_abs_pos_embed(
                pos_embed,
                new_size=[int(patches.shape[-2]), int(patches.shape[-1])],
                old_size=list(self._grid),
                num_prefix_tokens=0,
            )
        patches = patches.flatten(2).transpose(1, 2) + pos_embed
        teachers = (omni.teacher_tokens + omni.teacher_pos_embed).expand(
            x.shape[0], -1, -1
        )
        tokens = torch.cat([teachers, patches], dim=1)
        n_teachers = int(teachers.shape[1])
        mask = omni._attention_mask(
            n_teachers, int(patches.shape[1]), tokens.device
        ).to(tokens.dtype)
        kept: dict[int, torch.Tensor] = {}
        for index, block in enumerate(omni.blocks):
            tokens = block(tokens, mask)
            if index in keep:
                kept[index] = tokens[:, n_teachers:]
        return tokens, n_teachers, kept

    def embedding(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        tokens, n_teachers, _ = self._run_blocks(x)
        tokens = self.model.norm(tokens)
        embedding = tokens[:, :n_teachers].mean(dim=1, keepdim=True)
        # The tile embedding as one prefix token in front of the patches.
        output = torch.cat([embedding, tokens[:, n_teachers:]], dim=1)
        cls = output[:, 0]
        if mode == "concat":
            return torch.cat([cls, output[:, 1:].mean(1)], dim=-1)
        return cls

    def block_tokens(
        self, x: torch.Tensor, indices: list[int]
    ) -> list[torch.Tensor]:
        depth = len(self.model.blocks)
        wanted = {int(i) for i in indices}
        if not wanted or not all(0 <= i < depth for i in wanted):
            raise ValueError(
                f"indices {list(indices)} must name blocks in [0, {depth})."
            )
        _, _, kept = self._run_blocks(x, keep=sorted(wanted))
        return [kept[i] for i in sorted(kept)]


def build() -> Omni:
    """The backbone, on the CPU, with its Hub weights."""
    # Before transformers reads the Hub cache path: .env carries HF_TOKEN,
    # HF_HOME.
    load_dotenv()
    from transformers import AutoModel

    model = AutoModel.from_pretrained(HF_REPO, trust_remote_code=True)
    return Omni(model, dynamic_img_size=True)
