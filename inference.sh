#!/usr/bin/env bash
set -euo pipefail

run_dataset() {
    local dataset=$1 upscale=$2
    local root="datasets/test/$dataset" output="results/DOVE/$dataset"
    local eval_args=(--metrics clipiqa)
    if [[ $dataset != VideoLQ ]]; then
        if [[ ! -d "$root/GT" ]]; then
            echo "Missing ground-truth directory: $root/GT" >&2
            return 1
        fi
        eval_args=(--gt "$root/GT" --metrics psnr,ssim,lpips,dists,clipiqa)
    fi

    python inference_script.py \
        --input_dir "$root/LQ-Video" \
        --model_path pretrained_models/DOVE \
        --output_path "$output" \
        --is_vae_st --upscale "$upscale"

    python eval_metrics.py --pred "$output" "${eval_args[@]}"
}

run_dataset UDM10 4
run_dataset SPMCS 4
run_dataset YouHQ40 4
run_dataset RealVSR 1
run_dataset MVSR4x 1
run_dataset VideoLQ 4
