import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file

from .degradation import (
    DegradationsWithShuffle, RandomBlur, RandomJPEGCompression, RandomNoise,
    RandomResize, RandomVideoCompression,
)
from .sampling import TrainingDataset
from .utils import (
    PromptCache, load_prompts, load_videos_with_root, normalize_video,
    paired_random_crop_video, random_crop_frames, read_video_frames, save_cache,
)

if TYPE_CHECKING:
    from finetune.trainer import Trainer


def _fingerprint(path: Path):
    info = path.stat()
    return str(path.resolve()), info.st_size, info.st_mtime_ns


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class RealSRDataset(TrainingDataset):
    def __init__(
        self,
        data_root: str,
        max_num_frames: int,
        height: int,
        width: int,
        video_column: str = None,
        caption_column: str = None,
        device: torch.device = None,
        trainer: "Trainer" = None,
        prompt_cache: str = "prompt_embeddings",
        *args,
        **kwargs,
    ) -> None:
        super().__init__()

        data_root = Path(data_root)
        # video/prompt 顺序对应
        self.videos = load_videos_with_root(video_column, data_root)
        if caption_column is None:
            self.prompts = [''] * len(self.videos)
        else:
            self.prompts = load_prompts(caption_column)
        cache_dir = data_root / "cache"
        self.prompt_cache = PromptCache(cache_dir / prompt_cache, self.prompts, trainer)
        self.crop_mode = trainer.args.crop_mode
        self.empty_ratio = trainer.args.empty_ratio
        self.is_cache = trainer.args.is_cache
        self.is_latent = trainer.args.is_latent
        self.max_num_frames = max_num_frames
        self.height = height
        self.width = width

        if 'youhq' in str(trainer.args.video_column).lower():
            self.inter_frames = min(self.max_num_frames + 10, 30)
        else:
            self.inter_frames = self.max_num_frames + 10 
        self.inter_height = math.ceil((self.height * 1.5) / 16) * 16
        self.inter_width = math.ceil((self.width * 1.5) / 16) * 16
        self.target_h = int(self.height / 4)
        self.target_w = int(self.width / 4)

        # Check if all video files exist
        if any(not path.is_file() for path in self.videos):
            raise ValueError(
                f"Some video files were not found. Please ensure that all video files exist in the dataset directory. Missing file: {next(path for path in self.videos if not path.is_file())}"
            )

        # Check if number of prompts matches number of videos
        if len(self.videos) != len(self.prompts):
            raise ValueError(
                f"Expected length of prompts and videos to be the same but found {len(self.prompts)=} and {len(self.videos)=}. Please ensure that the number of caption prompts and videos match in your dataset."
            )
        
        config = Path(trainer.args.degradation_config).read_bytes()
        if self.is_latent:
            self.encode_video = trainer.encode_video
            self._prepare_cache(cache_dir / "video_latent", trainer.args, config)
        self.init_degradtion(yaml.safe_load(config))

    def _prepare_cache(self, root: Path, args, degradation: bytes):
        vae = Path(args.model_path).resolve() / "vae"
        config = {
            "model": args.model_name, "vae": str(vae),
            "files": [_fingerprint(p) for p in sorted(vae.glob("*")) if p.is_file()],
            "resolution": args.train_resolution, "crop": self.crop_mode,
            "inter_frames": self.inter_frames, "precision": args.mixed_precision,
            "slicing": args.enable_slicing, "tiling": args.enable_tiling,
            "seed": args.seed, "degradation": hashlib.sha256(degradation).hexdigest(),
        }
        directory = root / "v2" / _digest(config)
        if self.is_cache:
            directory.mkdir(parents=True, exist_ok=True)
        self.latent_paths = [directory / (_digest(_fingerprint(v)) + ".safetensors") for v in self.videos]
        self.legacy_paths = {}
        if args.reuse_legacy_latents:
            # Only opt in when the old VAE and degradation settings are known to match.
            resolution = "x".join(map(str, args.train_resolution))
            for stem, count in Counter(v.stem for v in self.videos).items():
                if count == 1:
                    self.legacy_paths[stem] = [
                        root / quality / args.model_name / resolution / (stem + ".safetensors")
                        for quality in ("hq", "lq")
                    ]

    def __len__(self) -> int:
        return len(self.videos)

    def _pixels(self, index):
        hq, lq = self.preprocess(self.videos[index])
        lq = F.interpolate(lq, size=hq.shape[-2:], mode="bilinear", align_corners=False)
        return tuple(normalize_video(x).transpose(0, 1).contiguous() for x in (hq, lq))

    def precompute_latents(self, index):
        if not self.latent_paths[index].is_file():
            self._latents(index)

    def _latents(self, index):
        path = self.latent_paths[index]
        if path.is_file():
            pair = load_file(path)
            return pair["hq"], pair["lq"]

        legacy = self.legacy_paths.get(self.videos[index].stem)
        if legacy and all(p.is_file() for p in legacy):
            # Both legacy files used the same tensor key, including LQ.
            hq, lq = (load_file(p)["encoded_hq_video"] for p in legacy)
            if hq.shape != lq.shape or hq.ndim != 5 or hq.shape[0] != 1:
                raise ValueError(f"Invalid legacy latent pair: {legacy}")
        else:
            hq, lq = (self.encode_video(x.unsqueeze(0)).detach().cpu().contiguous() for x in self._pixels(index))
        if self.is_cache:
            save_cache({"hq": hq, "lq": lq}, path)
        return hq, lq

    def get_sample(self, index: int, mode: str) -> Dict[str, Any]:
        prompt = '' if random.random() < self.empty_ratio else self.prompts[index]
        sample = {
            "prompt": prompt,
            "prompt_embedding": self.prompt_cache(prompt),
            "video_metadata": {"num_frames": self.max_num_frames, "height": self.height, "width": self.width},
        }
        if self.is_latent:
            hq, lq = self._latents(index)
            frames, height, width = hq.shape[-3:]
            sample.update(encoded_hq_video=hq, encoded_lq_video=lq,
                          encoded_video_metadata={"num_frames": frames, "height": height, "width": width})
        else:
            sample["hq_video"], sample["lq_video"] = self._pixels(index)
        return sample

    def preprocess(self, video_path: Path) -> torch.Tensor:
        """
        Loads and preprocesses a video.

        Args:
            video_path: Path to the video file to load.

        Returns:
            torch.Tensor: Video tensor of shape [F, C, H, W] where:
                - F is number of frames
                - C is number of channels (3 for RGB)
                - H is height
                - W is width
        """
        if self.crop_mode == 'random_crop':
            frame_list = read_video_frames(video_path, self.inter_frames)
            crop_frame_list = random_crop_frames(frame_list, self.inter_frames, self.inter_height, self.inter_width)
            inter_H, interW, _ = crop_frame_list[0].shape
            inter_target_h = int(inter_H / 4)
            inter_target_w = int(interW / 4)

            if isinstance(self.degradation_with_shuffle.degradations[0],list):
                self.degradation_with_shuffle.degradations[0][0].params['target_size'] = (inter_target_h, inter_target_w)
            else:
                self.degradation_with_shuffle.degradations[1][0].params['target_size'] = (inter_target_h, inter_target_w)
            
            input_dict = dict(lqs=crop_frame_list)
            deg_frame_list = self.degrade(input_dict)['lqs']

            hq_frame_list, lq_frame_list = paired_random_crop_video(crop_frame_list, deg_frame_list, self.max_num_frames, self.target_h, self.target_w, 4, video_path)

            hq_tensor_list = [self.to_tensor(f) for f in hq_frame_list]
            lq_tensor_list = [self.to_tensor(f) for f in lq_frame_list]
            
            # [F, C, H, W]
            hq_video_tensor = torch.stack(hq_tensor_list, dim=0)
            lq_video_tensor = torch.stack(lq_tensor_list, dim=0)

            return hq_video_tensor, lq_video_tensor
        else:
            # TODO
            raise NotImplementedError(f"Crop mode {self.crop_mode} not implemented")

    def init_degradtion(self, opt) -> None:
        # Initialize first degradation operations
        self.random_blur_1 = RandomBlur(
            params=opt['degradation_1']['random_blur']['params'],
            keys=opt['degradation_1']['random_blur']['keys']
        )
        self.random_resize_1 = RandomResize(
            params=opt['degradation_1']['random_resize']['params'],
            keys=opt['degradation_1']['random_resize']['keys']
        )
        self.random_noise_1 = RandomNoise(
            params=opt['degradation_1']['random_noise']['params'],
            keys=opt['degradation_1']['random_noise']['keys']
        )
        self.random_jpeg_1 = RandomJPEGCompression(
            params=opt['degradation_1']['random_jpeg']['params'],
            keys=opt['degradation_1']['random_jpeg']['keys']
        )
        self.random_mpeg_1 = RandomVideoCompression(
            params=opt['degradation_1']['random_mpeg']['params'],
            keys=opt['degradation_1']['random_mpeg']['keys']
        )
        
        # Initialize second degradation operations
        self.random_blur_2 = RandomBlur(
            params=opt['degradation_2']['random_blur']['params'],
            keys=opt['degradation_2']['random_blur']['keys']
        )
        self.random_resize_2 = RandomResize(
            params=opt['degradation_2']['random_resize']['params'],
            keys=opt['degradation_2']['random_resize']['keys']
        )
        self.random_noise_2 = RandomNoise(
            params=opt['degradation_2']['random_noise']['params'],
            keys=opt['degradation_2']['random_noise']['keys']
        )
        self.random_jpeg_2 = RandomJPEGCompression(
            params=opt['degradation_2']['random_jpeg']['params'],
            keys=opt['degradation_2']['random_jpeg']['keys']
        )
        self.degradation_with_shuffle = DegradationsWithShuffle(
            degradations=opt['degradation_2']['degradation_with_shuffle']['degradations'],
            keys=opt['degradation_2']['degradation_with_shuffle']['keys']
        )
        
        # Define degradation sequence
        self.first_stage = [
            self.random_blur_1,
            self.random_resize_1, 
            self.random_noise_1,
            self.random_jpeg_1,
            self.random_mpeg_1
        ]
        
        self.second_stage = [
            self.random_blur_2,
            self.random_resize_2,
            self.random_noise_2,
            self.random_jpeg_2,
            self.degradation_with_shuffle
        ]

    def degrade(self, data):
        """
        Apply degradation pipeline to input data
        
        Args:
            data: dict containing frames to be processed (e.g., {'lqs': frame_list})
        
        Returns:
            dict: processed data with degraded frames
        """
        # Apply first stage degradations
        for degradation in self.first_stage:
            data = degradation(data)
        
        # Apply second stage degradations
        for degradation in self.second_stage:
            data = degradation(data)
            
        return data
    
    def to_tensor(self, frame):
        if isinstance(frame, np.ndarray):
            frame = torch.from_numpy(frame).float()
        else:
            frame = frame.float()
        if frame.ndim == 3 and frame.shape[-1] == 3:  # [H, W, C]
            frame = frame.permute(2, 0, 1).contiguous()  # [C, H, W]
        frame = torch.clamp(frame, 0.0, 255.0)
        return frame
