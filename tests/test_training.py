import random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import BatchSampler

from finetune.datasets.real_sr_dataset import RealSRDataset
from finetune.datasets.sampling import TrainingSampler, isolated_rng
from finetune.datasets.utils import pad_validation_video
from finetune.trainer import Trainer
from finetune.utils.metric_utils import EdgeDetectionModel, evaluate_video_metrics


@pytest.mark.parametrize("edges", [False, True])
def test_perceptual_reduction_and_gradient(edges):
    trainer = object.__new__(Trainer)
    trainer.perceptual_weight = 2.5
    trainer.perceptual_metric = torch.nn.MSELoss()
    edge = trainer.edge_detection_model = EdgeDetectionModel() if edges else None
    x = torch.rand(2, 3, 3, 8, 8, requires_grad=True)
    y = torch.rand_like(x)
    terms = []
    for pred, target in zip(x.unbind(2), y.unbind(2)):
        terms.append(trainer.perceptual_metric(pred, target))
        if edge:
            terms.append(trainer.perceptual_metric(edge(pred), edge(target)))
    expected = torch.stack(terms).mean() * trainer.perceptual_weight
    actual = trainer._compute_perceptual_loss(x, y)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x), torch.autograd.grad(expected, x))


def test_independent_frames_keep_time_and_gradient():
    video = torch.rand(2, 3, 4, 6, 8, requires_grad=True)
    transform = Mock(side_effect=lambda x: x[:, :2, :, ::2].square())
    actual = Trainer._map_frames(transform, video)
    assert transform.call_count == 1
    assert transform.call_args.args[0].shape == (8, 3, 1, 6, 8)
    expected = video[:, :2, :, ::2].square()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), video), torch.autograd.grad(expected.sum(), video))


def test_no_gt_and_short_metric_batch():
    video = torch.zeros(5, 3, 7, 9)
    video[-1] = 1
    padded = pad_validation_video(video)
    assert padded.shape == (9, 3, 8, 12)
    assert (padded[5:, :, :7, :9] == 1).all()
    nr = Mock(side_effect=lambda x: x.mean(dim=(1, 2, 3)))
    fr = Mock(side_effect=lambda x, y: (x - y).abs().mean())
    opts = dict(models={"clipiqa": nr, "psnr": fr}, batch_size=2, device="cpu")
    assert evaluate_video_metrics(video, **opts) == {"clipiqa": 0.2}
    assert nr.call_count == 3 and not fr.called
    assert evaluate_video_metrics(video, torch.zeros_like(video), **opts)["psnr"] == 0.2


@pytest.mark.parametrize("size,world", [(1, 4), (13, 2), (15, 1)])
def test_sampler_replays_padded_batches(size, world):
    sampler = TrainingSampler(size, 2, world, seed=42, image_ratio=0.8)
    sampler.set_epoch(2)
    batches = BatchSampler(sampler, 2, drop_last=False)
    shards = [batches] if world == 1 else [BatchSamplerShard(batches, world, rank) for rank in range(world)]
    samples = []
    for group in zip(*shards):
        step = [item for batch in group for item in batch]
        assert len({mode for _, mode, _ in step}) == 1
        samples.extend(step)
    assert sorted(index for index, _, _ in samples[:size]) == list(range(size))
    assert len({seed for _, _, seed in samples}) == len(samples)
    assert samples[:len(sampler)] == list(sampler)


def test_rng_isolation_even_on_failure():
    def draw():
        return random.random(), np.random.rand(), torch.rand(()).item()

    with isolated_rng(seed=42):
        expected = draw()
    with isolated_rng(seed=42):
        with pytest.raises(RuntimeError), isolated_rng(seed=5):
            draw()
            raise RuntimeError
        assert draw() == expected


def test_latent_cache_keeps_pairs_separate_and_skips_pixels(tmp_path):
    dataset = object.__new__(RealSRDataset)
    dataset.videos = [tmp_path / folder / "clip.mp4" for folder in ("a", "b")]
    for path in dataset.videos:
        path.parent.mkdir()
        path.touch()
    dataset.is_cache = True
    dataset.inter_frames = 30
    dataset.crop_mode = "random_crop"
    args = SimpleNamespace(
        model_name="dove-s1", model_path=tmp_path, train_resolution=(25, 32, 32),
        mixed_precision="bf16", enable_slicing=True, enable_tiling=True, seed=42,
        reuse_legacy_latents=True,
    )
    dataset._prepare_cache(tmp_path, args, b"first")
    first, second = dataset.latent_paths
    assert first != second and not dataset.legacy_paths
    dataset._pixels = Mock(return_value=(torch.ones(3, 2, 8, 8), torch.zeros(3, 2, 8, 8)))
    dataset.encode_video = Mock(side_effect=lambda x: x * 2)
    dataset.precompute_latents(0)
    dataset.precompute_latents(0)
    hq, lq = dataset._latents(0)
    assert hq.shape == lq.shape == (1, 3, 2, 8, 8)
    assert hq.min() == 2 and lq.max() == 0
    assert dataset._pixels.call_count == 1 and dataset.encode_video.call_count == 2
    dataset._prepare_cache(tmp_path, args, b"second")
    assert dataset.latent_paths[0] != first
