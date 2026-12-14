<div align="center">
<p align="center"> <img src="assets/DOVE_logo.png" width="480px"> </p>
</div>


# DOVE: Efficient One-Step Diffusion Model for Real-World Video Super-Resolution

[Zheng Chen](https://zhengchen1999.github.io/), [Zichen Zou](https://github.com/zzctmd), [Kewei Zhang](), [Xiongfei Su](https://ieeexplore.ieee.org/author/37086348852), [Xin Yuan](https://en.westlake.edu.cn/faculty/xin-yuan.html), [Yong Guo](https://www.guoyongcs.com/), and [Yulun Zhang](http://yulunzhang.com/), "DOVE: Efficient One-Step Diffusion Model for Real-World Video Super-Resolution", NeurIPS 2025

<div>
<a href="https://github.com/zhengchen1999/DOVE/releases" style="text-decoration: none;">
<img src="https://img.shields.io/github/downloads/zhengchen1999/DOVE/total?color=green&style=flat&cacheSeconds=3600&v=2">
</a>
<a href="https://visitor-badge.laobi.icu/badge?page_id=zhengchen1999/DOVE" style="text-decoration: none;">
<img src="https://visitor-badge.laobi.icu/badge?page_id=zhengchen1999/DOVE">
</a>
<a href="https://github.com/zhengchen1999/DOVE/stargazers" style="text-decoration: none;">
<img src="https://img.shields.io/github/stars/zhengchen1999/DOVE?style=social&cacheSeconds=3600&v=2">
</a>
</div>

[[paper](https://openreview.net/pdf?id=DkJImu7t3A)] [[project](https://zheng-chen.cn/DOVE)] [[arXiv](https://arxiv.org/abs/2505.16239)] [[supplementary material](https://github.com/zhengchen1999/DOVE/releases/download/v1/Supplementary_Material.pdf)] [[dataset](https://drive.google.com/drive/folders/1e7CyNzfJBa2saWvPr2HI2q_FJhLIc-Ww?usp=drive_link)] [[pretrained models](https://drive.google.com/drive/folders/1wj9jY0fn6prSWJ7BjJOXfxC0bs8skKbQ?usp=sharing)]



#### 🔥🔥🔥 News

- **2025-12-11:**  Released the [DOVE Stage-1 weight](https://drive.google.com/file/d/1JgoF8XMJ50ora32GTjAhsFQZx48vwUDR/view?usp=drive_link) to facilitate training. 📦📦📦
- **2025-10-12:**  Training code and the [HQ-VSR](https://drive.google.com/file/d/1a4-n8WpV8rJar5qOFJ0GyivhZCv5bCQD/view?usp=sharing) dataset have been released. 🚀🚀🚀
- **2025-10-11:** The [project](https://zheng-chen.cn/DOVE) page is online, containing more visual results. 🌈🌈🌈
- **2025-9-18:** DOVE is accepted at NeurIPS 2025. 🎉🎉🎉
- **2025-6-09:** Test datasets, inference scripts, and pretrained models are available. ⭐️⭐️⭐️
- **2025-5-22:** This repo is released.

---

> **Abstract:** Diffusion models have demonstrated promising performance in real-world video super-resolution (VSR). However, the dozens of sampling steps they require, make inference extremely slow. Sampling acceleration techniques, particularly single-step, provide a potential solution. Nonetheless, achieving one step in VSR remains challenging, due to the high training overhead on video data and stringent fidelity demands. To tackle the above issues, we propose DOVE, an efficient one-step diffusion model for real-world VSR. DOVE is obtained by fine-tuning a pretrained video diffusion model (*i.e.*, CogVideoX). To effectively train DOVE, we introduce the latent–pixel training strategy. The strategy employs a two-stage scheme to gradually adapt the model to the video super-resolution task.
> Meanwhile, we design a video processing pipeline to construct a high-quality dataset tailored for VSR, termed HQ-VSR. Fine-tuning on this dataset further enhances the restoration capability of DOVE. Extensive experiments show that DOVE exhibits comparable or superior performance to multi-step diffusion-based VSR methods. It also offers outstanding inference efficiency, achieving up to a **28×** speed-up over existing methods such as MGLD-VSR.

![](./assets/Compare.png)

---



<table border="0" style="width: 100%; text-align: center; margin-top: 20px;">
  <tr>
    <td>
      <video src="https://github.com/user-attachments/assets/4ad0ca78-6cca-48c0-95a5-5d5554093f7d" controls autoplay loop></video>
    </td>
    <td>
      <video src="https://github.com/user-attachments/assets/e5b5d247-28af-43fd-b32c-1f1b5896d9e7" controls autoplay loop></video>
    </td>
  </tr>
</table>




---

### Training Strategy

![](./assets/Strategy.png)

---

### Video Processing Pipeline

![](./assets/Pipeline.png)




## 🔖 TODO

- [x] Release testing code.
- [x] Release pre-trained models.
- [x] Release training code.
- [ ] Release the video processing pipeline.
- [x] Release HQ-VSR dataset.
- [x] Release project page.
- [ ] Provide WebUI.
- [ ] Provide HuggingFace demo.

## ⚙️ Dependencies

- Python 3.11
- PyTorch 2.6.0 with CUDA 12.4
- Diffusers 0.35 or newer

```bash
# Clone the github repo and go to the default directory 'DOVE'.
git clone https://github.com/zhengchen1999/DOVE.git
cd DOVE

# Creates the persistent project-local .venv and installs the locked cu124 stack.
uv sync --locked

# Verify that the host driver can run the locked CUDA build.
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The project uses `pyproject.toml` and the committed `uv.lock` as the source of
truth. PyTorch and TorchVision are pinned to the official CUDA 12.4 wheel
index, while the NVIDIA driver remains provided by the host. Run commands with
`uv run`, for example `uv run bash finetune/train_ddp_wan_s1.sh`; activating
`.venv` manually is optional.

## 🔗 Contents

1. [Datasets](#datasets)
1. [Models](#models)
1. [Training](#training)
1. [Testing](#testing)
1. [Results](#results)
1. [Acknowledgements](#acknowledgements)

## <a name="datasets"></a>📁 Datasets

### 🗳️ Train Datasets

We use two datasets for model training: **HQ-VSR** and **DIV2K-HR**. All datasets should be placed in the directory `datasets/train/`.

| Dataset      | Type  | # Videos / Images | Download                                                     |
| ------------ | ----- | ----------------- | ------------------------------------------------------------ |
| **HQ-VSR**   | Video | 2,055             | [Google Drive](https://drive.google.com/file/d/1a4-n8WpV8rJar5qOFJ0GyivhZCv5bCQD/view?usp=sharing) |
| **DIV2K-HR** | Image | 800               | [Official Link](http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip) |

All datasets should follow this structure:

```shell
datasets/
└── train/
    ├── HQ-VSR/
    └── DIV2K_train_HR/
```

> 💡 **HQ-VSR description:**
>
> - Construct using our four-stage video processing pipeline.
> - Extract 2,055 videos from [OpenVid-1M](https://github.com/NJU-PCALab/OpenVid-1M), suitable for video super-resolution (VSR) training.
> - Detailed configuration and statistics are provided in the paper.

### 🗳️ Test Datasets

We provide several real-world and synthetic test datasets for evaluation. All datasets follow a consistent directory structure:

| Dataset |    Type    | # Num |                           Download                           |
| :------ | :--------: | :---: | :----------------------------------------------------------: |
| UDM10   | Synthetic  |  10   | [Google Drive](https://drive.google.com/file/d/1AmGVSCwMm_OFPd3DKgNyTwj0GG2H-tG4/view?usp=drive_link) |
| SPMCS   | Synthetic  |  30   | [Google Drive](https://drive.google.com/file/d/1b2uktCFPKS-R1fTecWcLFcOnmUFIBNWT/view?usp=drive_link) |
| YouHQ40 | Synthetic  |  40   | [Google Drive](https://drive.google.com/file/d/1zO23UCStxL3htPJQcDUUnUeMvDrysLTh/view?usp=sharing) |
| RealVSR | Real-world |  50   | [Google Drive](https://drive.google.com/file/d/1wr4tTiCvQlqdYPeU1dmnjb5KFY4VjGCO/view?usp=drive_link) |
| MVSR4x  | Real-world |  15   | [Google Drive](https://drive.google.com/file/d/16sesBD_9Xx_5Grtx18nosBw1w94KlpQt/view?usp=drive_link) |
| VideoLQ | Real-world |  50   | [Google Drive](https://drive.google.com/file/d/1lh0vkU_llxE0un1OigJ0DWPQwt1i68Vn/view?usp=drive_link) |

All datasets are hosted [here](https://drive.google.com/drive/folders/1yNKG6rtTNtZQY8qL74GoQwA0jgjBUEby?usp=sharing). Make sure the path (`datasets/test/`) is correct before running inference.

The directory structure is as follows:

```shell
datasets/
└── test/
    └── [DatasetName]/
        ├── GT/         # Ground Truth: folder of high-quality frames (one per clip)
        ├── GT-Video/   # Ground Truth (video version): lossless MKV format
        ├── LQ/         # Low-quality Input: folder of degraded frames (one per clip)
        └── LQ-Video/   # Low-Quality Input (video version): lossless MKV format
```

## <a name="models"></a>📦 Models

We provide pretrained weights for DOVE and DOVE-2B.

| Model Name            |                   Description                    | HuggingFace |                         Google Drive                         |                          Baidu Disk                          | Visual Results                                               |
| :-------------------- | :----------------------------------------------: | :---------: | :----------------------------------------------------------: | :----------------------------------------------------------: | ------------------------------------------------------------ |
| DOVE (Stage-1)        | Base version, built on CogVideoX1.5-5B, Stage-1; |    TODO     | [Download](https://drive.google.com/file/d/1JgoF8XMJ50ora32GTjAhsFQZx48vwUDR/view?usp=drive_link) |                             TODO                             | TODO                                                         |
| DOVE (Stage-2, Final) | Base version, built on CogVideoX1.5-5B, Stage-2; |    TODO     | [Download](https://drive.google.com/file/d/1Nl3XoJndMtpu6KPFcskUTkI0qWBiSXF2/view?usp=drive_link) | [Download](https://pan.baidu.com/s/12u-w6TtFlxn9s99gWuIAxw?pwd=fs43) | [Download](https://drive.google.com/drive/folders/1J92X1amVijH9dNWGQcz-6Cx44B7EipWr?usp=drive_link) |
| DOVE-2B               |      Smaller version, based on CogVideoX-2B      |    TODO     |                             TODO                             |                             TODO                             | TODO                                                         |

> Place downloaded model files into the `pretrained_models/` folder, e.g., `pretrained_models/DOVE`.

## <a name="training"></a>🔧 Training

> **Note:** The included `finetune/accelerate_config.yaml` is configured for 4 GPUs. Check `nvidia-smi` first and set its `gpu_ids` to idle physical GPU IDs (currently `0, 1, 2, 3`); use LoRA fine-tuning if memory is limited.
> All training entry points use the shared Accelerate configuration and default
> to DeepSpeed ZeRO-2 (`finetune/configs/zero2.yaml`).
> For multi-node training, share `output_dir` and the dataset cache across nodes.
> Allow space for one extra checkpoint during saves. Set `checkpointing_limit: 1`
> to keep only the latest checkpoint. When branching from an older checkpoint,
> use a new `output_dir` to avoid overwriting later steps.

Training and resume notes:

- Stage-2 chooses the modality once per global microbatch (`image_ratio`) before
  degradation. Frames share a VAE batch, not a temporal context. Leave VAE
  slicing enabled if memory is limited.
- New checkpoints include `data_state.json`. Keep the dataset order, seed,
  batch size, world size and accumulation unchanged for reproducible sampling.
  Older checkpoints still load; their data position is estimated from the step.
  The new sampling and validation RNG streams need not match older runs.
- With `is_latent: true`, Stage-1 caches each HQ/LQ pair under `video_latent/v2`.
  Old caches are left untouched. Only set `reuse_legacy_latents: true` if the
  original data, VAE and degradation settings match. Ambiguous stems are rebuilt.
- Set `validation_ref_videos: null` for no-reference validation. Adjust
  `validation_metric_batch_size` (default 4, set to 1 for frame-wise evaluation)
  to fit available memory.

- Prepare Datasets and Pretrained Models. Download the following resources and place them in the specified directories:

  | Type                    | Dataset / Model                                              | Path                 |
  | ----------------------- | ------------------------------------------------------------ | -------------------- |
  | Training                | [HQ-VSR](https://drive.google.com/file/d/1a4-n8WpV8rJar5qOFJ0GyivhZCv5bCQD/view?usp=sharing), [DIV2K-HR](http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip) | `datasets/train/`    |
  | Testing                 | [UDM10](https://drive.google.com/file/d/1AmGVSCwMm_OFPd3DKgNyTwj0GG2H-tG4/view?usp=drive_link) | `datasets/test/`     |
  | Pretrained model        | [CogVideoX1.5-5B](https://huggingface.co/zai-org/CogVideoX1.5-5B) | `pretrained_models/` |
  | Stage-1 weight (select) | [DOVE-Stage1](https://drive.google.com/file/d/1JgoF8XMJ50ora32GTjAhsFQZx48vwUDR/view?usp=drive_link) | `pretrained_models/` |

- Build Dataset Statistics. Run the following commands to generate training and testing data statistics:

  ```bash
  # 🔹 Train dataset
  python finetune/scripts/prepare_dataset.py --dir datasets/train/HQ-VSR
  python finetune/scripts/prepare_dataset.py --dir datasets/train/DIV2K_train_HR
  # 🔹 Testing dataset
  python finetune/scripts/prepare_dataset.py --dir datasets/test/UDM10/GT-Video
  python finetune/scripts/prepare_dataset.py --dir datasets/test/UDM10/LQ-Video
  ```

- 🔹 Stage-1 (Latent-Space): Adaptation. Enter the `finetune/` directory and perform the first-stage training (latent-space) using:

  ```bash
  cd finetune
  bash train_ddp_one_s1.sh
  ```

  This step fine-tunes the pretrained **CogVideoX1.5-5B** model to adapt to the VSR task.

- 🔹 Stage-2 (Pixel-Space): Refinement. After Stage-1 training, convert the checkpoint into a loadable SFT weight:

  ```bash
  python scripts/prepare_sft_ckpt.py \
      --checkpoint_dir checkpoint/DOVE-s1/checkpoint-10000 \
      --weights_source ../pretrained_models/CogVideoX1.5-5B
  ```

  > [!NOTE]
  >
  > You can skip Stage-1 training by directly using our released [DOVE Stage-1 weight](https://drive.google.com/file/d/1JgoF8XMJ50ora32GTjAhsFQZx48vwUDR/view?usp=drive_link), which can be loaded as the input checkpoint for Stage-2.

  Then, run the second-stage fine-tuning:

  ```bash
  bash train_ddp_one_s2.sh
  ```

  This stage further adjusts the model in pixel space to enhance the video restoration.

### Wan2.1-T2V-1.3B training

Wan training uses the official Diffusers checkpoint, matching the component
layout already used by the CogVideoX training pipeline:

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --local-dir pretrained_models/Wan2.1-T2V-1.3B-Diffusers
```

Run Stage-1 with `bash finetune/train_ddp_wan_s1.sh`. Before Stage-2, assemble
the trained transformer with the same original Wan source directory:

```bash
cd finetune
python scripts/prepare_sft_ckpt.py \
    --checkpoint_dir checkpoint/DOVE-Wan-s1/checkpoint-10000 \
    --weights_source ../pretrained_models/Wan2.1-T2V-1.3B-Diffusers
bash train_ddp_wan_s2.sh
```

The checkpoint preparation script keeps the Diffusers component layout and
replaces only the trained transformer weights.

- After Stage-2, convert the final checkpoint to a loadable format:

  ```bash
  python scripts/prepare_sft_ckpt.py \
      --checkpoint_dir checkpoint/DOVE-s2/checkpoint-500 \
      --weights_source ../pretrained_models/CogVideoX1.5-5B
  ```

## <a name="testing"></a>🔨 Testing

- We provide inference commands below. Before running, make sure to download the corresponding pretrained models and test datasets.

- For more options and usage, please refer to [inference_script.py](inference_script.py).

- The full testing commands are provided in the shell script: [inference.sh](inference.sh).

> **💡 Prompt Optimization:** DOVE uses an empty prompt (`""`). To accelerate inference, we pre-load the empty prompt embedding from `pretrained_models/prompt_embeddings`. When the prompt is empty, the pre-loaded embedding is used directly, bypassing text encoding and reducing overhead.

```shell
# Check GPU utilization, then select an idle GPU (for example, GPU 2).
nvidia-smi
export CUDA_VISIBLE_DEVICES=2

# 🔹 Demo inference
python inference_script.py \
    --input_dir datasets/demo \
    --model_path pretrained_models/DOVE \
    --output_path results/DOVE/demo \
    --is_vae_st \
    --save_format yuv420p

# 🔹 Reproduce paper results
python inference_script.py \
    --input_dir datasets/test/UDM10/LQ-Video \
    --model_path pretrained_models/DOVE \
    --output_path results/DOVE/UDM10 \
    --is_vae_st \

# 🔹 Evaluate quantitative metrics
python eval_metrics.py \
    --gt datasets/test/UDM10/GT \
    --pred results/DOVE/UDM10 \
    --metrics psnr,ssim,lpips,dists,clipiqa
```

> 💡 If you encounter out-of-memory (OOM) issues, you can enable chunk-based testing by setting the following parameters: tile_size_hw, overlap_hw, chunk_len, and overlap_t.
>
> 💡 Default save format is `yuv444p`. If playback fails, try `save_format=yuv420p` (may slightly affect metrics).
>
> **TODO:** Add metric computation scripts for FasterVQA, DOVER, and $E^*_{warp}$.

## <a name="results"></a>🔎 Results

We achieve state-of-the-art performance on real-world video super-resolution. Visual results are available at [Google Drive](https://drive.google.com/drive/folders/1J92X1amVijH9dNWGQcz-6Cx44B7EipWr?usp=drive_link).

<details open>
<summary>Quantitative Results (click to expand)</summary>

- Results in Tab. 2 of the main paper

<p align="center">
  <img width="900" src="assets/Quantitative.png">
</p>
- Complexity Comparison in Tab. 2 of the supplementary material

<p align="center">
  <img width="900" src="assets/Quantitative-2.png">
</p>

</details>

<details open>
<summary>Qualitative Results (click to expand)</summary>

- Results in Fig. 4 of the main paper

<p align="center">
  <img width="900" src="assets/Qualitative-1.png">
</p>
<details>
<summary>More Qualitative Results</summary>




- More results in Fig. 3 of the supplementary material

<p align="center">
  <img width="900" src="assets/Qualitative-2-1.png">
</p>



- More results in Fig. 4 of the supplementary material

<p align="center">
  <img width="900" src="assets/Qualitative-2-2.png">
</p>


- More results in Fig. 5 of the supplementary material

<p align="center">
  <img width="900" src="assets/Qualitative-3-1.png">
  <img width="900" src="assets/Qualitative-3-2.png">
</p>


- More results in Fig. 6 of the supplementary material

<p align="center">
  <img width="900" src="assets/Qualitative-4-1.png">
  <img width="900" src="assets/Qualitative-4-2.png">
</p>


- More results in Fig. 7 of the supplementary material

<p align="center">
  <img width="900" src="assets/Qualitative-5-1.png">
  <img width="900" src="assets/Qualitative-5-2.png">
</p>

</details>

</details>

## <a name="citation"></a>📎 Citation

If you find the code helpful in your research or work, please cite the following paper(s).

```
@inproceedings{chen2025dove,
  title={DOVE: Efficient One-Step Diffusion Model for Real-World Video Super-Resolution},
  author={Chen, Zheng and Zou, Zichen and Zhang, Kewei and Su, Xiongfei and Yuan, Xin and Guo, Yong and Zhang, Yulun},
  booktitle={NeurIPS},
  year={2025}
}
```

## <a name="acknowledgements"></a>💡 Acknowledgements

This project is based on [CogVideo](https://github.com/THUDM/CogVideo) and [Open-Sora](https://github.com/hpcaitech/Open-Sora).
