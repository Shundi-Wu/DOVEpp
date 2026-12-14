import torch
import numpy as np
import pyiqa
from pyiqa.default_model_configs import DEFAULT_CONFIGS
import torchvision.transforms as transforms
from torch import nn 

fr_metrics = {name for name, cfg in DEFAULT_CONFIGS.items() if cfg.get('metric_mode') == 'FR'}

def rgb_to_y(img):
    # img: [B, 3, H, W] in [0,1]
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    y = 0.257 * r + 0.504 * g + 0.098 * b + 0.0625
    return y

def crop_border(img, crop):
    # C, H, W
    return img[:, :, crop:-crop, crop:-crop]

def match_resolution(gt_frames, pred_frames, is_center=False, name=None):
    frames, _, height, width = map(min, zip(gt_frames.shape, pred_frames.shape))

    def crop(video):
        top = (video.shape[-2] - height) // 2 if is_center else 0
        left = (video.shape[-1] - width) // 2 if is_center else 0
        return video[:frames, :, top:top + height, left:left + width]

    if name and gt_frames.shape != pred_frames.shape:
        print(f"[{name}] Matching GT and prediction to {frames} frames at {height}x{width}")
    return crop(gt_frames), crop(pred_frames)


@torch.no_grad()
def evaluate_video_metrics(
    pred_video: torch.Tensor,
    ref_video: torch.Tensor = None,
    models: dict = None,
    crop: int = 0,
    test_y_channel: bool = False,
    device: torch.device = None,
    batch_mode: bool = False,
    name: str = None,
    batch_size: int | None = None,
) -> dict:
    """Evaluate [F,C,H,W] clips in [0,1], weighting the final short batch by frame count."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if ref_video is not None:
        ref_video, pred_video = match_resolution(ref_video, pred_video, name=name)
    if batch_size is None:
        batch_size = len(pred_video) if batch_mode else 1
    if batch_size < 1 or not len(pred_video):
        raise ValueError("Expected a nonempty video and positive metric batch size")

    active = {}
    for metric, model in (models or {}).items():
        needs_ref = metric in fr_metrics or getattr(model, 'metric_mode', None) == 'FR'
        if not needs_ref or ref_video is not None:
            active[metric] = (model, needs_ref)
    if not active:
        return {}

    scores = {metric: [] for metric in active}
    for start in range(0, len(pred_video), batch_size):
        pred = pred_video[start:start + batch_size].to(device)
        if crop > 0:
            pred = crop_border(pred, crop)
        if ref_video is not None:
            ref = ref_video[start:start + batch_size].to(device)
            if crop > 0:
                ref = crop_border(ref, crop)
            pair = (rgb_to_y(pred), rgb_to_y(ref)) if test_y_channel else (pred, ref)
        for metric, (model, needs_ref) in active.items():
            score = model(*pair) if needs_ref else model(pred)
            scores[metric].append(score.double().mean() * len(pred))

    return {
        metric: round((torch.stack(values).sum() / len(pred_video)).item(), 4)
        for metric, values in scores.items()
    }


if __name__ == '__main__':
    pred_path = 'results/Val-Metric-Demo-Retest/000.mp4'
    gt_path = 'dataset/VideoSR/UDM10/GT_video/000.mp4'

    import decord
    decord.bridge.set_bridge("torch")

    def read_video_with_decord(video_path):
        video_reader = decord.VideoReader(video_path)
        frames = video_reader.get_batch(list(range(len(video_reader))))  # [F, H, W, C], uint8
        frames = frames.permute(0, 3, 1, 2).float() / 255.0  # [F, C, H, W], float32
        return frames
    
    import cv2
    def read_video_tensor(path):
        """Load video from mp4 and return tensor in [F, C, H, W], normalized to [0,1]."""
        cap = cv2.VideoCapture(path)
        frames = []
        while True:
            success, frame = cap.read()
            if not success:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame.astype(np.float32) / 255.0
            frames.append(torch.from_numpy(frame).permute(2, 0, 1))  # [C, H, W]
        cap.release()
        return torch.stack(frames, dim=0)  # [F, C, H, W]

    pred_video1 = read_video_with_decord(pred_path)
    gt_video1 = read_video_with_decord(gt_path)

    pred_video = read_video_tensor(pred_path)
    gt_video = read_video_tensor(gt_path)

    def compare_videos(t1: torch.Tensor, t2: torch.Tensor, name=''):
        diff = (t1 - t2).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        print(f"{name}  Max pixel diff  : {max_diff:.6f}")
        print(f"{name}  Mean pixel diff : {mean_diff:.6f}")

    compare_videos(pred_video1, pred_video, name='Predicted Video')

    compare_videos(gt_video1, gt_video, name='Ground Truth Video')

    models = {
        'psnr': pyiqa.create_metric('psnr').cuda().eval(),
        'ssim': pyiqa.create_metric('ssim').cuda().eval(),
        'lpips': pyiqa.create_metric('lpips').cuda().eval(),
        'dists': pyiqa.create_metric('dists').cuda().eval(),
        'clipiqa': pyiqa.create_metric('clipiqa').cuda().eval(),
        'musiq': pyiqa.create_metric('musiq').cuda().eval(),
        'niqe': pyiqa.create_metric('niqe').cuda().eval(),
    }
    results = evaluate_video_metrics(
        pred_video=pred_video,
        ref_video=gt_video,
        models=models,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        name='test_video'
    )

    print("Evaluation Results:")
    for k, v in results.items():
        print(f"{k.upper()}: {v}")

class EdgeDetectionModel(nn.Module):
    def __init__(self):
        super(EdgeDetectionModel, self).__init__()
        # Sobel filters for edge detection
        self.sobel_x = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.sobel_y = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        
        sobel_x_kernel = torch.tensor([[-1., 0., 1.],
                                       [-2., 0., 2.],
                                       [-1., 0., 1.]])
        sobel_y_kernel = torch.tensor([[-1., -2., -1.],
                                       [ 0.,  0.,  0.],
                                       [ 1.,  2.,  1.]])
        
        self.sobel_x.weight = nn.Parameter(sobel_x_kernel.view(1, 1, 3, 3))
        self.sobel_y.weight = nn.Parameter(sobel_y_kernel.view(1, 1, 3, 3))
        self.sobel_x.weight.requires_grad = False
        self.sobel_y.weight.requires_grad = False

    def forward(self, x):
        # Convert to grayscale if needed
        if x.shape[1] == 3:
            x = transforms.Grayscale()(x)
        
        # Apply Sobel filters
        edge_x = self.sobel_x(x)
        edge_y = self.sobel_y(x)
        
        # Calculate gradient magnitude (edge detection result)
        edges = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)
        
        return edges