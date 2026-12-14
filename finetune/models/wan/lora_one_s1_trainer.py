from typing import Dict

import torch
import torch.nn.functional as F
from typing_extensions import override

from .base import WanTrainerBase
from ..utils import register


class WanS1Trainer(WanTrainerBase):
    """Stage-1 Wan trainer: one-step LQ-to-HQ regression in latent space."""

    @override
    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.args.is_latent:
            lq_latent = batch["encoded_lq_videos"].to(self.accelerator.device)
            hq_latent = batch["encoded_hq_videos"].to(self.accelerator.device)
        else:
            with torch.no_grad():
                mixed_video = torch.cat(
                    [batch["lq_videos"], batch["hq_videos"]], dim=0
                ).to(self.accelerator.device)
                mixed_latent = self.encode_video(mixed_video)
                lq_latent, hq_latent = mixed_latent.chunk(2, dim=0)

        predicted_hq_latent = self.predict_clean_latent(
            lq_latent,
            batch["prompt_embeddings"],
        )
        return F.mse_loss(
            predicted_hq_latent.float(),
            hq_latent.float(),
            reduction="mean",
        )


register("wan-s1", "lora", WanS1Trainer)
