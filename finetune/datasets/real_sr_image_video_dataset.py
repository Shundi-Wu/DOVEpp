import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .degradation import (
    DegradationsWithShuffle, RandomBlur, RandomJPEGCompression, RandomNoise,
    RandomResize, RandomVideoCompression,
)
from .sampling import TrainingDataset
from .utils import (
    PromptCache, load_prompts, load_videos_with_root, normalize_video,
    paired_random_crop_video, random_crop_frames, read_video_frames, read_video_or_image,
)

if TYPE_CHECKING:
    from finetune.trainer import Trainer


class RealSRImageVideoDataset(TrainingDataset):
    def __init__(
        self,
        data_root: str,
        max_num_frames: int,
        height: int,
        width: int,
        video_column: str = None,
        image_data_root: str = None,
        image_column: str = None,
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
        self.images = load_videos_with_root(image_column, image_data_root)
        if not self.videos:
            raise ValueError("The video dataset is empty")
        if not self.images:
            raise ValueError("The image dataset is empty")
        if len(self.images) > len(self.videos):
            repeat_times = math.ceil(len(self.images) / len(self.videos))
            self.videos = (self.videos * repeat_times)[:len(self.images)]

        if caption_column is None:
            self.prompts = [''] * len(self.videos)
        else:
            self.prompts = load_prompts(caption_column)
        self.prompt_cache = PromptCache(data_root / "cache" / prompt_cache, self.prompts, trainer)
        self.crop_mode = trainer.args.crop_mode
        self.max_num_frames = max_num_frames
        self.height = height
        self.width = width

        with open(trainer.args.degradation_config, 'r') as f:
            self.opt = yaml.safe_load(f)
        
        # Initialize degradation operations
        self.init_degradtion(self.opt)
        if 'youhq' in str(trainer.args.video_column).lower():
            self.inter_frames = 30
        else:
            self.inter_frames = self.max_num_frames + 10 
        self.inter_height = math.ceil((self.height * 1.5) / 16) * 16
        self.inter_width = math.ceil((self.width * 1.5) / 16) * 16
        # self.inter_target_h = int(self.inter_height / 4)
        # self.inter_target_w = int(self.inter_width / 4)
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
        
    def __len__(self) -> int:
        return len(self.videos)

    def get_sample(self, index: int, mode: str) -> Dict[str, Any]:
        # The sampler has already selected one modality for the entire batch.
        path = self.images[index % len(self.images)] if mode == 'image' else self.videos[index]
        lq, hq = self.preprocess_image_video(path, mode)
        return {
            "hq_video": hq[0],
            "lq_video": lq[0],
            "prompt_embedding": self.prompt_cache(self.prompts[index]),
        }

    def preprocess_image_video(self, item_path: Path, mode: str):
        # Current shape of frames: [F, C, H, W]
        item_hq_frames, item_lq_frames = self.preprocess(item_path, mode)
        H_, W_ = item_hq_frames.shape[2], item_hq_frames.shape[3]
        item_lq_frames_resize = F.interpolate(item_lq_frames, size=(H_, W_), mode="bilinear", align_corners=False)

        # Convert to [B, C, F, H, W]
        item_hq_frames = normalize_video(item_hq_frames)
        item_hq_frames = item_hq_frames.unsqueeze(0)
        item_hq_frames = item_hq_frames.permute(0, 2, 1, 3, 4).contiguous()
        # Convert to [B, C, F, H, W]
        item_lq_frames_resize = normalize_video(item_lq_frames_resize)
        item_lq_frames_resize = item_lq_frames_resize.unsqueeze(0)
        item_lq_frames_resize = item_lq_frames_resize.permute(0, 2, 1, 3, 4).contiguous()
        return item_lq_frames_resize, item_hq_frames

    def preprocess(self, video_path: Path, mode: str) -> torch.Tensor:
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
            if mode == 'image':
                frame_list = read_video_or_image(video_path, 1)
                crop_frame_list = random_crop_frames(frame_list, 1, self.inter_height, self.inter_width)
            else:
                frame_list = read_video_frames(video_path, self.inter_frames)
                crop_frame_list = random_crop_frames(frame_list, self.inter_frames, self.inter_height, self.inter_width)
            inter_H, interW, _ = crop_frame_list[0].shape
            inter_target_h = int(inter_H / 4)
            inter_target_w = int(interW / 4)

            if mode == 'image':
                self.random_resize_3.params['target_size'] = (inter_target_h, inter_target_w)
            else:
                if isinstance(self.degradation_with_shuffle.degradations[0],list):
                    self.degradation_with_shuffle.degradations[0][0].params['target_size'] = (inter_target_h, inter_target_w)
                else:
                    self.degradation_with_shuffle.degradations[1][0].params['target_size'] = (inter_target_h, inter_target_w)
            
            input_dict = dict(lqs=crop_frame_list)
            deg_frame_list = self.degrade(input_dict, mode)['lqs']

            if mode == 'image':
                max_num_frames = 1
            else:
                max_num_frames = self.max_num_frames
            hq_frame_list, lq_frame_list = paired_random_crop_video(crop_frame_list, deg_frame_list, max_num_frames, self.target_h, self.target_w, 4)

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
        # not applicable for images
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
        
        # Initialize third degradation operations
        self.random_resize_3 = RandomResize(
            params=opt['degradation_3']['random_resize']['params'],
            keys=opt['degradation_3']['random_resize']['keys']
        )
        self.random_blur_3 = RandomBlur(
            params=opt['degradation_3']['random_blur']['params'],
            keys=opt['degradation_3']['random_blur']['keys']
        )
        
        # Define degradation sequence
        self.first_stage = [
            self.random_blur_1,
            self.random_resize_1, 
            self.random_noise_1,
            self.random_jpeg_1,
        ]
        
        self.second_stage = [
            self.random_blur_2,
            self.random_resize_2,
            self.random_noise_2,
            self.random_jpeg_2,
        ]

        self.third_shuffle = [
            self.degradation_with_shuffle,
        ]
        
        self.third_stage = [
            self.random_resize_3,
            self.random_blur_3,
        ]

    def degrade(self, data, mode):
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

        if mode == 'video':
            data = self.random_mpeg_1(data)
        
        # Apply second stage degradations
        for degradation in self.second_stage:
            data = degradation(data)
        
        # Apply third stage degradations
        if mode == 'video':
            for degradation in self.third_shuffle:
                data = degradation(data)
        else:
            for degradation in self.third_stage:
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
