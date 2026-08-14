#!/data/data/com.termux/files/usr/bin/bash
#
# termux_setup.sh  —  one-time environment setup for Curvion_AI on a
# Samsung Galaxy S26 running Termux.
#
# IMPORTANT REALITY CHECK:
# A Galaxy S26 has ~12-16 GB RAM and an ARM Mali/Adreno GPU with no CUDA.
# Full transformer fine-tuning of even a 4B model is NOT feasible on-device
# in PyTorch. This script therefore installs a CPU-only, memory-light stack
# and provides a way to:
#   (a) prepare/build the dataset on-device (works fine), and
#   (b) run a TINY QLoRA micro-segment with paged optimizers if you insist on
#       on-device training (expect minutes per step; useful only for testing).
# For real training use the Kaggle notebook; the phone is for dataset prep,
# checkpoint management, and inference of small quantized models (via MNN/llama.cpp).
#
# Usage:   bash termux/termux_setup.sh
#
set -e

echo "==> Updating Termux packages"
pkg update -y && pkg upgrade -y

echo "==> Installing base toolchain"
pkg install -y python git rust clang make cmake openssl \
    libjpeg-turbo zlib fftw openblas

echo "==> Upgrading pip and installing CPU-only ML stack"
# torch CPU wheel for aarch64 — may need to fall back to a build if unavailable
pip install --upgrade pip setuptools wheel
pip install --only-binary :all: \
    numpy pandas scipy scikit-learn \
    transformers==4.51.3 accelerate datasets \
    safetensors sentencepiece protobuf \
    huggingface_hub || pip install \
    numpy pandas scipy scikit-learn \
    transformers==4.51.3 accelerate datasets \
    safetensors sentencepiece protobuf \
    huggingface_hub

echo "==> torch (CPU, aarch64)"
pip install torch --index-url https://download.pytorch.org/whl/cpu || \
    pip install torch

echo "==> bitsandbytes/peft are GPU-only; installing peft (CPU compatible) only"
pip install peft

echo
echo "Setup complete. Next steps on the phone:"
echo "  1. Clone the repo:  git clone https://github.com/JaySce81/curvion-ai-training.git"
echo "  2. Also clone DataRelease, then:"
echo "     python scripts/prepare_dataset.py --data-root ../DataRelease --out data/curvion_sft.jsonl"
echo "  3. For real training use notebooks/curvion_kaggle_train.ipynb on a Kaggle GPU."
echo "  4. For an on-device micro-test: bash termux/termux_micro_train.sh"
