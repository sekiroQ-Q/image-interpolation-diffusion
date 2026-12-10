#!/usr/bin/env bash
# Downloads the three checkpoints the baseline needs (~6.1 GB) into ./checkpoints.
#  - SD 2.1-base (512, eps-prediction). stabilityai/stable-diffusion-2-1-base was
#    removed from Hugging Face; sd2-community hosts an unmodified copy.
#  - thibaud's SD2.1 OpenPose ControlNet (control weights only, fp16)
#  - OpenPose body model used by the ControlNet annotator
# The CLIP ViT-L/14 ranking model (~0.9 GB) is fetched by open_clip on first use.
set -euo pipefail
cd "$(dirname "$0")/../checkpoints" 2>/dev/null || { mkdir -p "$(dirname "$0")/../checkpoints"; cd "$(dirname "$0")/../checkpoints"; }
get() { [ -s "$1" ] && echo "have $1" || curl -L --fail -C - -o "$1" "$2"; }
get v2-1_512-ema-pruned.safetensors https://huggingface.co/sd2-community/stable-diffusion-2-1-base/resolve/main/v2-1_512-ema-pruned.safetensors
get control_v11p_sd21_openpose.safetensors https://huggingface.co/thibaud/controlnet-sd21/resolve/main/control_v11p_sd21_openpose.safetensors
get body_pose_model.pth https://huggingface.co/lllyasviel/Annotators/resolve/main/body_pose_model.pth
ls -la
