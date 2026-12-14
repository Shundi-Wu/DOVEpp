import hashlib
import json
import logging
import math
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pyiqa
import numpy as np

import diffusers
import torch
from torchvision import transforms
import transformers
import wandb
from accelerate.accelerator import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    gather_object,
    set_seed,
    broadcast,
)
from diffusers.optimization import get_scheduler
from diffusers.pipelines import DiffusionPipeline
from diffusers.utils.export_utils import export_to_video
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from finetune.constants import LOG_LEVEL, LOG_NAME
from finetune.datasets import RealSRDataset, RealSRImageVideoDataset
from finetune.datasets.sampling import TrainingSampler, isolated_rng
from finetune.datasets.utils import (
    load_images,
    load_prompts,
    load_videos,
    prompt_filename,
    preprocess_image_with_resize,
    preprocess_video_with_resize,
    preprocess_video_match,
    pad_validation_video,
    save_cache,
)
from finetune.schemas import Args, Components, State
from finetune.utils import (
    cast_training_params,
    free_memory,
    get_memory_statistics,
    get_optimizer,
    get_resume_step,
    prune_checkpoints,
    string_to_filename,
    unwrap_model,
    evaluate_video_metrics,
)
from finetune.utils.metric_utils import EdgeDetectionModel, fr_metrics
from finetune.utils.RAFT.raft_bi import RAFT_bi

logger = get_logger(LOG_NAME, LOG_LEVEL)

_DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,  # FP16 is Only Support for CogVideoX-2B
    "bf16": torch.bfloat16,
}


class Trainer:
    # If set, should be a list of components to unload (refer to `Components``)
    UNLOAD_LIST: List[str] = None

    def __init__(self, args: Args) -> None:
        self.args = args
        self.state = State(
            weight_dtype=self.__get_training_dtype(),
            train_frames=self.args.train_resolution[0],
            train_height=self.args.train_resolution[1],
            train_width=self.args.train_resolution[2],
        )

        self.components: Components = self.load_components()
        self.accelerator: Accelerator = None
        self.dataset: Dataset = None
        self.data_loader: DataLoader = None

        self.optimizer = None
        self.lr_scheduler = None

        self._init_distributed()
        self._init_logging()
        self._init_directories()

        self.state.using_deepspeed = self.accelerator.state.deepspeed_plugin is not None

    def _init_distributed(self):
        logging_dir = Path(self.args.output_dir, "logs")
        project_config = ProjectConfiguration(
            project_dir=self.args.output_dir, logging_dir=logging_dir
        )
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        init_process_group_kwargs = InitProcessGroupKwargs(
            backend="nccl", timeout=timedelta(seconds=self.args.nccl_timeout)
        )
        mixed_precision = "no" if torch.backends.mps.is_available() else self.args.mixed_precision
        report_to = None if self.args.report_to.lower() == "none" else self.args.report_to

        accelerator = Accelerator(
            project_config=project_config,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
            log_with=report_to,
            kwargs_handlers=[ddp_kwargs, init_process_group_kwargs],
        )

        # Disable AMP for MPS.
        if torch.backends.mps.is_available():
            accelerator.native_amp = False

        self.accelerator = accelerator
        
        ds_config = getattr(self.accelerator.state.deepspeed_plugin, "deepspeed_config", None)
        if ds_config is not None:
            if "optimizer" in ds_config:
                # TODO: only support adamw
                if self.args.optimizer == "adamw":
                    ds_config["optimizer"] = {
                        "type": "AdamW",
                        "params": {
                            "lr": self.args.learning_rate,
                            "betas": (self.args.beta1, self.args.beta2),
                            "eps": self.args.epsilon,
                            "weight_decay": self.args.weight_decay,
                            "torch_adam": True,
                            "adam_w_mode": True
                        }
                    }
                else:
                    raise ValueError(f"Unsupported optimizer: {self.args.optimizer}")
            if "scheduler" in ds_config:
                # TODO: only supprot constant_with_warmup和decay_with_warmup
                if self.args.lr_scheduler == "constant_with_warmup":
                    ds_config["scheduler"] = {
                        "type": "WarmupLR",
                        "params": {
                            "warmup_min_lr": 0.0, # diffusers constant_with_warmup
                            "warmup_max_lr": self.args.learning_rate,
                            "warmup_type": self.args.lr_warmup_type,
                            "warmup_num_steps": self.args.lr_warmup_steps,
                        }
                    }
                elif self.args.lr_scheduler == "decay_with_warmup":
                    ds_config["scheduler"] = {
                        "type": "WarmupDecayLR",
                        "params": {
                            "warmup_min_lr": 0.0,
                            "warmup_max_lr": self.args.learning_rate,
                            "warmup_type": self.args.lr_warmup_type,
                            "warmup_num_steps": self.args.lr_warmup_steps,
                            "total_num_steps": "auto",
                        }
                    }
                else:
                    raise ValueError(f"Unsupported scheduler: {self.args.lr_scheduler}")
            if "gradient_clipping" in ds_config:
                ds_config["gradient_clipping"] = self.args.max_grad_norm

        if self.args.seed is not None:
            set_seed(self.args.seed)

    def _init_logging(self) -> None:
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=LOG_LEVEL,
        )
        if self.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()

        logger.info("Initialized Trainer")
        logger.info(f"Accelerator state: \n{self.accelerator.state}", main_process_only=False)

    def _init_directories(self) -> None:
        if self.accelerator.is_main_process:
            self.args.output_dir = Path(self.args.output_dir)
            self.args.output_dir.mkdir(parents=True, exist_ok=True)

    def check_setting(self) -> None:
        # Check for unload_list
        if self.UNLOAD_LIST is None:
            logger.warning(
                "\033[91mNo unload_list specified for this Trainer. All components will be loaded to GPU during training.\033[0m"
            )
        else:
            for name in self.UNLOAD_LIST:
                if name not in self.components.model_fields:
                    raise ValueError(f"Invalid component name in unload_list: {name}")

    def prepare_models(self) -> None:
        logger.info("Initializing models")

        if self.components.vae is not None:
            if self.args.enable_slicing:
                self.components.vae.enable_slicing()
            if self.args.enable_tiling:
                self.components.vae.enable_tiling()

        self.state.transformer_config = self.components.transformer.config

    def prepare_dataset(self) -> None:
        logger.info("Initializing dataset and dataloader")
        self.components.vae.requires_grad_(False)
        self.components.text_encoder.requires_grad_(False)
        self.prepare_empty_prompt_cache()

        dataset_cls = {
            "real-sr": RealSRDataset,
            "real-sr-image-video": RealSRImageVideoDataset,
        }[self.args.model_type]
        self.dataset = dataset_cls(
            **self.args.model_dump(),
            device=self.accelerator.device,
            max_num_frames=self.state.train_frames,
            height=self.state.train_height,
            width=self.state.train_width,
            trainer=self,
        )

        precompute = self.args.is_cache and (self.args.is_latent or self.args.is_prompt_latent)
        self._place_training_encoders(precompute=precompute)
        if precompute:
            rank, world = self.accelerator.process_index, self.accelerator.num_processes
            self.dataset.prompt_cache.precompute(rank, world)
            if self.args.is_latent:
                # No collation, padding, or transfer of cached examples back to the GPU.
                for index in range(rank, len(self.dataset), world):
                    self.dataset.precompute_latents(index)
            self.accelerator.wait_for_everyone()
            self._place_training_encoders()
            free_memory()

        seed = self.args.seed
        if seed is None:
            seed = torch.empty((), dtype=torch.long, device=self.accelerator.device).random_()
            seed = broadcast(seed).item()
        self.training_sampler = TrainingSampler(
            len(self.dataset), self.args.batch_size, self.accelerator.num_processes, seed, self.args.image_ratio
        )
        workers = self.args.num_workers
        if workers and not precompute and (self.args.is_latent or not self.args.empty_prompt):
            # A cache miss can call a GPU encoder, which cannot run in forked workers.
            logger.warning("Using num_workers=0 because training may require online encoding in the dataset")
            workers = 0
        self.data_loader = DataLoader(
            self.dataset,
            collate_fn=self.collate_fn,
            batch_size=self.args.batch_size,
            num_workers=workers,
            pin_memory=self.args.pin_memory,
            sampler=self.training_sampler,
            generator=torch.Generator().manual_seed(seed),
        )

    def _place_training_encoders(self, *, precompute: bool = False) -> None:
        # Restore the same placement after validation, including Wan's fp32 VAE.
        device = self.accelerator.device
        use_vae = precompute or not (self.args.is_latent and self.args.is_cache)
        prompts_cached = self.args.is_cache and (self.args.is_latent or self.args.is_prompt_latent)
        use_text = not self.args.empty_prompt and (precompute or not prompts_cached)
        self.components.vae.to(device if use_vae else "cpu", dtype=self.get_vae_dtype())
        self.components.text_encoder.to(device if use_text else "cpu", dtype=self.state.weight_dtype)

    def get_vae_dtype(self) -> torch.dtype:
        """Return the dtype used by the frozen VAE during training.

        CogVideoX follows the mixed-precision training dtype. Wan overrides
        this hook because its VAE is expected to encode and decode in fp32.
        """
        return self.state.weight_dtype

    def prepare_empty_prompt_cache(self) -> None:
        """Create the model-specific empty prompt embedding before workers start.

        CogVideoX and Wan both expose 4096-dimensional text embeddings, but
        they use different text encoders and their cache files are not
        interchangeable. Generating the cache here also avoids concurrent GPU
        text encoding from data-loader workers on the first training run.
        """
        if not self.args.empty_prompt:
            return

        cache_path = self.args.data_root / "cache" / self.args.prompt_cache / prompt_filename("")

        if self.accelerator.is_main_process and not cache_path.exists():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.components.text_encoder.to(self.accelerator.device, dtype=self.state.weight_dtype)
            with torch.no_grad():
                prompt_embedding = self.encode_text("")[0].detach().cpu().contiguous()
            self.components.text_encoder.to("cpu")
            save_cache({"prompt_embedding": prompt_embedding}, cache_path)
            logger.info(f"Saved empty prompt embedding to {cache_path}")
        self.accelerator.wait_for_everyone()

    def prepare_trainable_parameters(self):
        logger.info("Initializing trainable parameters")

        # For mixed precision training we cast all non-trainable weights to half-precision
        # as these weights are only used for inference, keeping weights in full precision is not required.
        weight_dtype = self.state.weight_dtype

        if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
            # due to pytorch#99272, MPS does not yet support bfloat16.
            raise ValueError(
                "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
            )

        # For LoRA, we freeze all the parameters
        # For SFT, we train all the parameters in transformer model
        for attr_name, component in vars(self.components).items():
            if hasattr(component, "requires_grad_"):
                if self.args.training_type == "sft" and attr_name == "transformer":
                    component.requires_grad_(True)
                else:
                    component.requires_grad_(False)

        if self.args.training_type == "lora":
            transformer_lora_config = LoraConfig(
                r=self.args.rank,
                lora_alpha=self.args.lora_alpha,
                init_lora_weights=True,
                target_modules=self.args.target_modules,
            )
            self.components.transformer.add_adapter(transformer_lora_config)
            self.__prepare_saving_loading_hooks(transformer_lora_config)

        # Load components needed for training to GPU (except transformer), and cast them to the specified data type
        ignore_list = ["transformer"] + self.UNLOAD_LIST
        self.__move_components_to_device(dtype=weight_dtype, ignore_list=ignore_list)

        if self.args.gradient_checkpointing:
            self.components.transformer.enable_gradient_checkpointing()

    def prepare_optimizer(self) -> None:
        logger.info("Initializing optimizer and lr scheduler")

        # Make sure the trainable params are in float32
        cast_training_params([self.components.transformer], dtype=torch.float32)

        # For LoRA, we only want to train the LoRA weights
        # For SFT, we want to train all the parameters
        trainable_parameters = list(
            filter(lambda p: p.requires_grad, self.components.transformer.parameters())
        )

        self.save_trainable_param_status()

        transformer_parameters_with_lr = {
            "params": trainable_parameters,
            "lr": self.args.learning_rate,
        }
        params_to_optimize = [transformer_parameters_with_lr]
        self.state.num_trainable_parameters = sum(p.numel() for p in trainable_parameters)

        use_deepspeed_opt = (
            self.accelerator.state.deepspeed_plugin is not None
            and "optimizer" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        optimizer = get_optimizer(
            params_to_optimize=params_to_optimize,
            optimizer_name=self.args.optimizer,
            learning_rate=self.args.learning_rate,
            beta1=self.args.beta1,
            beta2=self.args.beta2,
            beta3=self.args.beta3,
            epsilon=self.args.epsilon,
            weight_decay=self.args.weight_decay,
            use_deepspeed=use_deepspeed_opt,
        )

        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.args.train_steps is None:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
            self.state.overwrote_max_train_steps = True

        use_deepspeed_lr_scheduler = (
            self.accelerator.state.deepspeed_plugin is not None
            and "scheduler" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        total_training_steps = self.args.train_steps * self.accelerator.num_processes
        num_warmup_steps = self.args.lr_warmup_steps * self.accelerator.num_processes

        if use_deepspeed_lr_scheduler:
            from accelerate.utils import DummyScheduler

            lr_scheduler = DummyScheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                total_num_steps=total_training_steps,
                num_warmup_steps=num_warmup_steps,
            )
        else:
            lr_scheduler = get_scheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_training_steps,
                num_cycles=self.args.lr_num_cycles,
                power=self.args.lr_power,
            )

        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def prepare_for_training(self) -> None:
        self.perceptual_metric = None
        self.edge_detection_model = None
        if self.args.use_perceptual_loss:
            # Preserve the existing priority when multiple weights are positive.
            for name, weight, use_edges in (
                ("dists", self.args.ea_dists_weight, True),
                ("dists", self.args.dists_weight, False),
                ("lpips", self.args.ea_lpips_weight, True),
                ("lpips", self.args.lpips_weight, False),
            ):
                if weight <= 0:
                    continue
                self.perceptual_metric = pyiqa.create_metric(name, device=self.accelerator.device, as_loss=True)
                self.perceptual_weight = weight
                if use_edges:
                    self.edge_detection_model = EdgeDetectionModel().to(self.accelerator.device)
                break

        if self.args.use_optical_flow:
            self.raft = RAFT_bi("./utils/RAFT/raft-things.pth", device=self.accelerator.device)

        self.components.transformer, self.optimizer, self.data_loader, self.lr_scheduler = (
            self.accelerator.prepare(
                self.components.transformer, self.optimizer, self.data_loader, self.lr_scheduler
            )
        )

        # We need to recalculate our total training steps as the size of the training dataloader may have changed.
        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.state.overwrote_max_train_steps:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
        # Afterwards we recalculate our number of training epochs
        self.args.train_epochs = math.ceil(self.args.train_steps / num_update_steps_per_epoch)
        self.state.num_update_steps_per_epoch = num_update_steps_per_epoch

    def _compute_perceptual_loss(self, generated_video: torch.Tensor, hq_video: torch.Tensor) -> torch.Tensor:
        if self.perceptual_metric is None:
            return generated_video.new_zeros((), dtype=torch.float32)

        # pyiqa as_loss averages over the batch, including all independent frames.
        pred = generated_video.transpose(1, 2).flatten(0, 1).float()
        target = hq_video.transpose(1, 2).flatten(0, 1).float()
        loss = self.perceptual_metric(pred, target)
        edges = self.edge_detection_model
        if edges is not None:
            loss = (loss + self.perceptual_metric(edges(pred), edges(target))) * 0.5
        return loss * self.perceptual_weight

    def prepare_for_validation(self):
        validation_videos = load_videos(self.args.validation_dir / self.args.validation_videos)
        self.eval_metric_list = {}
        for name in self.args.eval_metric_list.lower().split(','):
            name = name.strip()
            if not name or (self.args.validation_ref_videos is None and name in fr_metrics):
                continue
            try:
                self.eval_metric_list[name] = pyiqa.create_metric(name, device=self.accelerator.device).eval()
            except Exception as e:
                logger.warning(f"Failed to initialize metric '{name}': {e}")

        if self.args.validation_ref_videos is not None:
            validation_ref_videos = load_images(self.args.validation_dir / self.args.validation_ref_videos)
        else:
            validation_ref_videos = [None] * len(validation_videos)

        if self.args.validation_images is not None:
            validation_images = load_images(self.args.validation_dir / self.args.validation_images)
        else:
            validation_images = [None] * len(validation_videos)

        if self.args.validation_prompts is not None:
            validation_prompts = load_prompts(self.args.validation_dir / self.args.validation_prompts)
        else:
            validation_prompts = [''] * len(validation_videos)

        if not len(validation_videos) == len(validation_prompts) == len(validation_images) == len(validation_ref_videos):
            raise ValueError("Validation lists must have the same number of entries")
        self.state.validation_prompts = validation_prompts
        self.state.validation_images = validation_images
        self.state.validation_videos = validation_videos
        self.state.validation_ref_videos = validation_ref_videos

    def prepare_trackers(self) -> None:
        logger.info("Initializing trackers")
        exp_name = self.args.output_dir.name
        tracker_name = self.args.tracker_name or "finetrainers-experiment"
        self.accelerator.init_trackers(tracker_name, config=self.args.model_dump(), init_kwargs={
            "wandb": {
                "name": exp_name,
                "dir": str(self.args.output_dir),
            }
        })

    def train(self) -> None:
        logger.info("Starting training")

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory before training start: {json.dumps(memory_statistics, indent=4)}")

        self.state.total_batch_size_count = (
            self.args.batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )
        info = {
            "trainable parameters": self.state.num_trainable_parameters,
            "total samples": len(self.dataset),
            "train epochs": self.args.train_epochs,
            "train steps": self.args.train_steps,
            "batches per device": self.args.batch_size,
            "total batches observed per epoch": len(self.data_loader),
            "train batch size total count": self.state.total_batch_size_count,
            "gradient accumulation steps": self.args.gradient_accumulation_steps,
        }
        logger.info(f"Training configuration: {json.dumps(info, indent=4)}")

        checkpoint = self.args.resume_from_checkpoint
        global_step = get_resume_step(checkpoint)
        if global_step >= self.args.train_steps:
            logger.info(f"Already at step {global_step}; no training steps remaining.")
            self.accelerator.end_training()
            return

        first_epoch, skip_batches = self._resume_position(checkpoint, global_step)
        self.prepare_trackers()
        if checkpoint is not None:
            self.accelerator.load_state(checkpoint)

        progress_bar = tqdm(
            range(0, self.args.train_steps),
            initial=global_step,
            desc="Training steps",
            disable=not self.accelerator.is_local_main_process,
        )

        accelerator = self.accelerator
        generator = torch.Generator(device=accelerator.device)
        if self.args.seed is not None:
            generator = generator.manual_seed(self.args.seed)
        self.state.generator = generator

        self.save_args_and_state()

        free_memory()

        for epoch in range(first_epoch, self.args.train_epochs):
            logger.debug(f"Starting epoch ({epoch + 1}/{self.args.train_epochs})")

            self.components.transformer.train()

            self.data_loader.set_epoch(epoch)
            loader = self.data_loader
            offset = skip_batches if epoch == first_epoch else 0
            if offset:
                loader = accelerator.skip_first_batches(loader, offset)
                loader.set_epoch(epoch)
            for step, batch in enumerate(loader, start=offset):
                logger.debug(f"Starting step {step + 1}")
                with accelerator.accumulate(self.components.transformer):
                    result = self.compute_loss(batch)
                    if isinstance(result, tuple):
                        loss, loss_dict = result
                    else:
                        loss = result
                        loss_dict = {"loss": loss.detach()}
                    del result
                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        if accelerator.distributed_type == DistributedType.DEEPSPEED:
                            grad_norm = self.components.transformer.get_global_grad_norm()
                        else:
                            grad_norm = accelerator.clip_grad_norm_(
                                self.components.transformer.parameters(), self.args.max_grad_norm
                            )

                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                if not accelerator.sync_gradients:
                    continue

                progress_bar.update(1)
                global_step += 1
                final_step = global_step >= self.args.train_steps
                if final_step or global_step % self.args.checkpointing_steps == 0:
                    self.__save_checkpoint(global_step, epoch, step + 1)

                if accelerator.is_local_main_process or accelerator.is_main_process:
                    # Transfer the detached losses together, only on logging steps.
                    values = torch.stack(tuple(loss_dict.values())).tolist()
                    logs = dict(zip(loss_dict, values))
                    logs["grad_norm"] = grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
                    logs["lr"] = self.lr_scheduler.get_last_lr()[0]
                    progress_bar.set_postfix(logs)

                if global_step % self.args.stastic_frequency == 0:
                    memory_statistics = get_memory_statistics()
                    logger.info(
                        f"Memory after iteration {global_step} (frequency: {self.args.stastic_frequency}): {json.dumps(memory_statistics, indent=4)}"
                    )

                if self.args.do_validation and (final_step or global_step % self.args.validation_steps == 0):
                    del loss
                    free_memory()
                    with self._validation_rng():
                        self.validate(global_step)

                if accelerator.is_main_process:
                    accelerator.log(logs, step=global_step)

                if final_step:
                    break
            if global_step >= self.args.train_steps:
                break

        accelerator.wait_for_everyone()
        del self.components
        free_memory()
        memory_statistics = get_memory_statistics()
        logger.info(f"Memory after training end: {json.dumps(memory_statistics, indent=4)}")

        accelerator.end_training()

    def _validation_rng(self):
        device = self.accelerator.device
        return isolated_rng(devices=[device] if device.type == 'cuda' else [])

    def validate(self, step: int) -> None:
        logger.info("Starting validation")

        accelerator = self.accelerator
        num_validation_samples = len(self.state.validation_prompts)

        if num_validation_samples == 0:
            logger.warning("No validation samples found. Skipping validation.")
            return

        self.components.transformer.eval()
        torch.set_grad_enabled(False)

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory before validation start: {json.dumps(memory_statistics, indent=4)}")

        #####  Initialize pipeline  #####
        pipe = self.initialize_pipeline()

        if self.state.using_deepspeed:
            # Can't using model_cpu_offload in deepspeed,
            # so we need to move all components in pipe to device
            # pipe.to(self.accelerator.device, dtype=self.state.weight_dtype)
            self.__move_components_to_device(
                dtype=self.state.weight_dtype, ignore_list=["transformer"]
            )
        else:
            # if not using deepspeed, use model_cpu_offload to further reduce memory usage
            # Or use pipe.enable_sequential_cpu_offload() to further reduce memory usage
            pipe.enable_model_cpu_offload(device=self.accelerator.device)

            # Convert all model weights to training dtype
            # Note, this will change LoRA weights in self.components.transformer to training dtype, rather than keep them in fp32
            pipe = pipe.to(dtype=self.state.weight_dtype)

        #################################

        all_processes_artifacts = []
        all_processes_metrics = []

        for i in range(num_validation_samples):
            if self.state.using_deepspeed and self.accelerator.deepspeed_plugin.zero_stage != 3:
                # Skip current validation on all processes but one
                if i % accelerator.num_processes != accelerator.process_index:
                    continue

            prompt = self.state.validation_prompts[i]
            image = self.state.validation_images[i]
            video = self.state.validation_videos[i]
            ref_video = self.state.validation_ref_videos[i]
            name_file = Path(video).stem

            if image is not None:
                image = preprocess_image_with_resize(
                    image, self.state.train_height, self.state.train_width
                )
                # Convert image tensor (C, H, W) to PIL images
                image = image.to(torch.uint8)
                image = image.permute(1, 2, 0).cpu().numpy()
                image = Image.fromarray(image)

            if self.args.raw_test:
                video = preprocess_video_match(video)
            else:
                video = preprocess_video_with_resize(
                    video, self.state.train_frames, self.state.train_height, self.state.train_width
                )
            # All SR validation paths upscale by four. Without GT use the unpadded input.
            target_f, _, height, width = video.shape
            target_h, target_w = height * 4, width * 4
            video_pil = video.round().clamp(0, 255).to(torch.uint8)
            video_pil = [Image.fromarray(frame.permute(1, 2, 0).cpu().numpy()) for frame in video_pil]
            if self.args.raw_test:
                video = pad_validation_video(video)

            if ref_video is not None:
                if self.args.raw_test:
                    ref_video = preprocess_video_match(ref_video)
                else:
                    ref_video = preprocess_video_with_resize(
                        ref_video, self.state.train_frames, self.state.train_height, self.state.train_width
                    )

                target_f, _, target_h, target_w = ref_video.shape

            logger.debug(
                f"Validating sample {i + 1}/{num_validation_samples} on process {accelerator.process_index}. Prompt: {prompt}",
                main_process_only=False,
            )
            validation_artifacts = self.validation_step(
                {"prompt": prompt, "image": image, "video": video_pil, "video_tensor": video, "ref_video": ref_video}, pipe
            )
            
            logger.info(f'{name_file}: {prompt}')

            if (
                self.state.using_deepspeed
                and self.accelerator.deepspeed_plugin.zero_stage == 3
                and not accelerator.is_main_process
            ):
                continue

            if isinstance(validation_artifacts[0][1], torch.Tensor):
                # For Tensor Output
                validation_artifacts_tensor = validation_artifacts[0][1].to(torch.float32)
                # [F, C, H, W] // 0, 1
                validation_artifacts_tensor = validation_artifacts_tensor.permute(1, 0, 2, 3).contiguous()
                validation_artifacts_tensor = validation_artifacts_tensor[:target_f, :, :target_h, :target_w]

                _video_tensor = (validation_artifacts_tensor * 255).clamp(0, 255).to(torch.uint8)
                # Convert each frame: [C, H, W] -> [H, W, C] -> numpy -> PIL
                pil_frames = [Image.fromarray(frame.permute(1, 2, 0).cpu().numpy()) for frame in _video_tensor]
                validation_artifacts = [("video", pil_frames)]
            else:
                # For PIL List Output
                frames = validation_artifacts[0][1][:target_f]
                validation_artifacts = [("video", [im.crop((0, 0, target_w, target_h)) for im in frames])]
                # [F, C, H, W] // 0, 1 (pyiqa 要求)
                transform = transforms.ToTensor()
                validation_artifacts_tensor = torch.stack([transform(frame) for frame in validation_artifacts[0][1]], dim=0).to(torch.float32)

            if ref_video is not None:
                ref_video = ref_video.to(torch.float32).clamp(0, 255) / 255.0
            
            if self.eval_metric_list:
                results_dict = evaluate_video_metrics(
                    pred_video=validation_artifacts_tensor,
                    ref_video=ref_video,
                    models=self.eval_metric_list,
                    device=self.accelerator.device,
                    name=name_file,
                    batch_size=self.args.validation_metric_batch_size,
                )
                all_processes_metrics.append(results_dict)

            prompt_filename = string_to_filename(prompt)[:25]
            # Calculate hash of reversed prompt as a unique identifier
            reversed_prompt = prompt[::-1]
            hash_suffix = hashlib.md5(reversed_prompt.encode()).hexdigest()[:5]

            artifacts = {
                "image": {"type": "image", "value": image},
                "video": {"type": "video", "value": video_pil},
            }
            for i, (artifact_type, artifact_value) in enumerate(validation_artifacts):
                artifacts.update(
                    {f"artifact_{i}": {"type": artifact_type, "value": artifact_value}}
                )
            logger.debug(
                f"Validation artifacts on process {accelerator.process_index}: {list(artifacts.keys())}",
                main_process_only=False,
            )

            for key, value in list(artifacts.items()):
                artifact_type = value["type"]
                artifact_value = value["value"]
                if artifact_type not in ["image", "video"] or artifact_value is None:
                    continue

                extension = "png" if artifact_type == "image" else "mp4"
                base_path = self.args.output_dir / "validation_res" / f'Step-{step}'
                subfolder = "validation" if key.startswith("artifact_") else "origin"
                save_path = base_path / subfolder
                save_path.mkdir(parents=True, exist_ok=True)
                filename = f"{accelerator.process_index}-{name_file}-{prompt_filename}-{hash_suffix}.{extension}"
                filename = str(save_path / filename)

                if artifact_type == "image":
                    logger.debug(f"Saving image to {filename}")
                    artifact_value.save(filename)
                    artifact_value = wandb.Image(filename)
                elif artifact_type == "video":
                    logger.debug(f"Saving video to {filename}")
                    export_to_video(artifact_value, filename, fps=self.args.gen_fps)
                    artifact_value = wandb.Video(filename, caption=prompt)

                all_processes_artifacts.append(artifact_value)

        all_artifacts = gather_object(all_processes_artifacts)
        all_metrics = gather_object(all_processes_metrics)

        if accelerator.is_main_process:
            if all_metrics and all_metrics[0]:
                metric_names = all_metrics[0].keys()
                averaged_metrics = {
                    name: round(np.mean([m[name] for m in all_metrics]), 4) for name in metric_names
                }
                metrics_logs = {}
                for k, v in averaged_metrics.items():
                    metrics_logs[k] = v
                logger.info(f"Validation metrics: {json.dumps(metrics_logs, indent=4)}")
                accelerator.log(metrics_logs, step=step)
            
            tracker_key = "validation"
            for tracker in accelerator.trackers:
                if tracker.name == "wandb":
                    image_artifacts = [
                        artifact for artifact in all_artifacts if isinstance(artifact, wandb.Image)
                    ]
                    video_artifacts = [
                        artifact for artifact in all_artifacts if isinstance(artifact, wandb.Video)
                    ]
                    tracker.log(
                        {
                            tracker_key: {"images": image_artifacts, "videos": video_artifacts},
                        },
                        step=step,
                    )

        ##########  Clean up  ##########
        if not self.state.using_deepspeed:
            pipe.remove_all_hooks()
            # Load models except those not needed for training
            self.__move_components_to_device(
                dtype=self.state.weight_dtype, ignore_list=self.UNLOAD_LIST
            )
            self.components.transformer.to(self.accelerator.device, dtype=self.state.weight_dtype)

            # Change trainable weights back to fp32 to keep with dtype after prepare the model
            cast_training_params([self.components.transformer], dtype=torch.float32)

        del pipe
        self._place_training_encoders()
        free_memory()
        accelerator.wait_for_everyone()
        ################################

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory after validation end: {json.dumps(memory_statistics, indent=4)}")
        torch.cuda.reset_peak_memory_stats(accelerator.device)

        torch.set_grad_enabled(True)
        self.components.transformer.train()

    def fit(self):
        self.check_setting()
        self.prepare_models()
        self.prepare_dataset()
        self.prepare_trainable_parameters()
        self.prepare_optimizer()
        self.prepare_for_training()
        if self.args.do_validation:
            with self._validation_rng():
                self.prepare_for_validation()
        self.train()

    def collate_fn(self, examples: List[Dict[str, Any]]):
        batch = {"prompt_embeddings": torch.stack([x["prompt_embedding"] for x in examples])}
        # S1 cached latents retain a leading singleton batch; raw pixels do not.
        cached = examples[0].get("encoded_hq_video") is not None
        combine = torch.cat if cached else torch.stack
        for quality in ("hq", "lq"):
            key = ("encoded_" if cached else "") + quality + "_video"
            batch[key + "s"] = combine([x[key] for x in examples])
        return batch

    @staticmethod
    def _map_frames(fn, video: torch.Tensor) -> torch.Tensor:
        # Stage-2 encodes/decodes independent frames, not a temporally compressed clip.
        batch, _, frames, _, _ = video.shape
        if frames == 1:
            return fn(video)
        inputs = video.transpose(1, 2).flatten(0, 1).unsqueeze(2)
        outputs = fn(inputs).squeeze(2)
        return outputs.unflatten(0, (batch, frames)).transpose(1, 2).contiguous()

    def load_components(self) -> Components:
        raise NotImplementedError

    def initialize_pipeline(self) -> DiffusionPipeline:
        raise NotImplementedError

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        # shape of input video: [B, C, F, H, W], where B = 1
        # shape of output video: [B, C', F', H', W'], where B = 1
        raise NotImplementedError

    def encode_text(self, text: str) -> torch.Tensor:
        # shape of output text: [batch size, sequence length, embedding dimension]
        raise NotImplementedError

    def compute_loss(self, batch) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return the loss, optionally with a nonempty dict of detached scalars on the same device."""
        raise NotImplementedError

    def validation_step(self) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        raise NotImplementedError

    def __get_training_dtype(self) -> torch.dtype:
        if self.args.mixed_precision == "no":
            return _DTYPE_MAP["fp32"]
        elif self.args.mixed_precision == "fp16":
            return _DTYPE_MAP["fp16"]
        elif self.args.mixed_precision == "bf16":
            return _DTYPE_MAP["bf16"]
        else:
            raise ValueError(f"Invalid mixed precision: {self.args.mixed_precision}")

    def __move_components_to_device(self, dtype, ignore_list: List[str] = []):
        ignore_list = set(ignore_list)
        components = self.components.model_dump()
        for name, component in components.items():
            if not isinstance(component, type) and hasattr(component, "to"):
                if name not in ignore_list:
                    if name == "vae":
                        vae_dtype = self.get_vae_dtype()
                        if component.dtype != vae_dtype:
                            component = component.to(dtype=vae_dtype)
                        component = component.to(self.accelerator.device)
                    else:
                        component = component.to(self.accelerator.device, dtype=dtype)
                    setattr(self.components, name, component)

    def load_transformer_for_lora_resume(self):
        """Reload the base transformer used by a resumed DeepSpeed LoRA run."""
        transformer_cls = unwrap_model(
            self.accelerator, self.components.transformer
        ).__class__
        return transformer_cls.from_pretrained(
            self.args.model_path,
            subfolder="transformer",
        )

    def __prepare_saving_loading_hooks(self, transformer_lora_config):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if self.accelerator.is_main_process:
                transformer_lora_layers_to_save = None

                for model in models:
                    if isinstance(
                        unwrap_model(self.accelerator, model),
                        type(unwrap_model(self.accelerator, self.components.transformer)),
                    ):
                        model = unwrap_model(self.accelerator, model)
                        transformer_lora_layers_to_save = get_peft_model_state_dict(model)
                    else:
                        raise ValueError(f"Unexpected save model: {model.__class__}")

                    # make sure to pop weight so that corresponding model is not saved again
                    if weights:
                        weights.pop()

                self.components.pipeline_cls.save_lora_weights(
                    output_dir,
                    transformer_lora_layers=transformer_lora_layers_to_save,
                )

        def load_model_hook(models, input_dir):
            if not self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                while len(models) > 0:
                    model = models.pop()
                    if isinstance(
                        unwrap_model(self.accelerator, model),
                        type(unwrap_model(self.accelerator, self.components.transformer)),
                    ):
                        transformer_ = unwrap_model(self.accelerator, model)
                    else:
                        raise ValueError(
                            f"Unexpected save model: {unwrap_model(self.accelerator, model).__class__}"
                        )
            else:
                transformer_ = self.load_transformer_for_lora_resume()
                transformer_.add_adapter(transformer_lora_config)

            lora_state_dict = self.components.pipeline_cls.lora_state_dict(input_dir)
            transformer_state_dict = {
                f'{k.replace("transformer.", "")}': v
                for k, v in lora_state_dict.items()
                if k.startswith("transformer.")
            }
            incompatible_keys = set_peft_model_state_dict(
                transformer_, transformer_state_dict, adapter_name="default"
            )
            if incompatible_keys is not None:
                # check only for unexpected keys
                unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
                if unexpected_keys:
                    logger.warning(
                        f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                        f" {unexpected_keys}. "
                    )

        self.accelerator.register_save_state_pre_hook(save_model_hook)
        self.accelerator.register_load_state_pre_hook(load_model_hook)

    def _data_layout(self):
        return {
            "samples": len(self.dataset),
            "batch_size": self.args.batch_size,
            "world_size": self.accelerator.num_processes,
            "accumulation": self.args.gradient_accumulation_steps,
        }

    def _resume_position(self, checkpoint, global_step):
        if checkpoint is None:
            return 0, 0
        path = checkpoint / "data_state.json"
        if path.is_file():
            data = json.loads(path.read_text())
            if data["layout"] == self._data_layout() and data["step"] == global_step:
                self.training_sampler.seed = data["seed"]
                return data["epoch"], data["batch"]
        logger.warning("Missing or incompatible sampler state; estimating data position from step %d", global_step)
        epoch, updates = divmod(global_step, self.state.num_update_steps_per_epoch)
        return epoch, updates * self.args.gradient_accumulation_steps

    def __save_checkpoint(self, global_step: int, epoch: int, batches: int):
        accelerator = self.accelerator
        save_path = self.args.output_dir / f"checkpoint-{global_step}"
        accelerator.save_state(str(save_path), safe_serialization=True)
        # Each rank writes its own state. Prune only after every shard is saved.
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            # Record consumed microbatches, not the worker-prefetched sampler cursor.
            if batches == len(self.data_loader):
                epoch, batches = epoch + 1, 0
            data = {
                "step": global_step, "seed": self.training_sampler.seed,
                "epoch": epoch, "batch": batches, "layout": self._data_layout(),
            }
            (save_path / "data_state.json").write_text(json.dumps(data))
            prune_checkpoints(save_path, self.args.checkpointing_limit)
        accelerator.wait_for_everyone()

    def save_args_and_state(self):
        if not self.accelerator.is_main_process:
            return
        output_path = Path(self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        save_dict = {
            "args": {k: str(v) for k, v in vars(self.args).items()},
            "state": {k: str(v) for k, v in vars(self.state).items()},
        }
        import yaml
        with open(output_path / "args.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(save_dict, f, sort_keys=False)

        ds_config = getattr(self.accelerator.state.deepspeed_plugin, "deepspeed_config", None)
        if ds_config is not None:
            config_path = output_path / "deepspeed_config.json"
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(ds_config, f, indent=2)

    def save_trainable_param_status(self):
        if not self.accelerator.is_main_process:
            return
        param_status = {}

        for name, param in self.components.transformer.named_parameters():
            param_status[name] = "trainable" if param.requires_grad else "frozen"

        output_path = Path(self.args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        save_path = output_path / "trainable_params.json"
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(param_status, f, indent=2)

        print(f"Saved parameter trainability info to {save_path}")
