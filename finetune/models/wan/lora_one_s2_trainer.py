from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from typing_extensions import override

from .base import WanTrainerBase
from ..utils import register


class WanS2Trainer(WanTrainerBase):
    """Stage-2 Wan trainer: pixel and temporal refinement through the VAE."""

    @override
    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        hq_video = batch["hq_videos"]
        with torch.no_grad():
            lq_latent = self._map_frames(self.encode_video, batch["lq_videos"])

        hq_video = (hq_video * 0.5 + 0.5).clamp(0.0, 1.0)
        hq_video = hq_video.to(self.accelerator.device)

        predicted_hq_latent = self.predict_clean_latent(
            lq_latent,
            batch["prompt_embeddings"],
        )
        generated_video = self._map_frames(self.decode_latents, predicted_hq_latent)
        generated_video = (generated_video * 0.5 + 0.5).clamp(0.0, 1.0)

        mse_loss = F.mse_loss(
            generated_video.float(),
            hq_video.float(),
            reduction="mean",
        )
        perceptual_loss = self._compute_perceptual_loss(generated_video, hq_video)

        if generated_video.shape[2] > 1 and self.args.frame_diff_weight != 0:
            generated_difference = (
                generated_video[:, :, 1:] - generated_video[:, :, :-1]
            )
            target_difference = hq_video[:, :, 1:] - hq_video[:, :, :-1]
            frame_difference_loss = (
                F.l1_loss(
                    generated_difference.float(),
                    target_difference.float(),
                )
                * self.args.frame_diff_weight
            )
        else:
            frame_difference_loss = generated_video.new_zeros((), dtype=torch.float32)

        loss = mse_loss + perceptual_loss + frame_difference_loss
        logs = {
            "perceptual_loss": perceptual_loss.detach(),
            "mse_loss": mse_loss.detach(),
            "frame_diff_loss": frame_difference_loss.detach(),
            "loss": loss.detach(),
        }
        return loss, logs


register("wan-s2", "lora", WanS2Trainer)
