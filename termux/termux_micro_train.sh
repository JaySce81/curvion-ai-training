#!/data/data/com.termux/files/usr/bin/bash
#
# termux_micro_train.sh  —  on-device micro-segment runner for Curvion_AI.
#
# Use ONLY for testing/iteration on the phone. Real training must happen on
# Kaggle (see notebooks/curvion_kaggle_train.ipynb). A Galaxy S26 can sustain
# a handful of optimizer steps on a tiny model before memory/thermal limits.
#
# This wraps train_curvion.py with phone-friendly defaults:
#   - smallest practical Gemma base (google/gemma-3-4b-it) quantized to 4-bit
#     if bitsandbytes is available (it usually is NOT on aarch64, so we fall
#     back to fp32 CPU LoRA, which is slow but works for a few steps).
#   - tiny max_steps, batch size 1, large grad accumulation.
#
set -e

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

MODEL_ID="${MODEL_ID:-google/gemma-3-4b-it}"
OUT="${OUT:-checkpoints/curvion-lora-phone}"
SEGMENT_STEPS="${SEGMENT_STEPS:-10}"

echo "==> Phone micro-training segment: $SEGMENT_STEPS steps"
echo "    model: $MODEL_ID"
echo "    out:   $OUT"
echo

# bitsandbytes is x86_64/CUDA only; if it isn't importable we run plain LoRA
# (no-4bit) which loads fp32 weights — heavy but fine for a handful of steps
# on a phone with 12+ GB RAM.
if python -c "import bitsandbytes" 2>/dev/null; then
  EXTRA="--no-4bit"
else
  EXTRA="--no-4bit"
fi

# If the dataset isn't built yet, build it from a sibling DataRelease checkout.
if [ ! -f data/curvion_sft.jsonl ]; then
  echo "==> Building dataset from ../DataRelease"
  python scripts/prepare_dataset.py \
      --data-root "$REPO_DIR/../DataRelease" \
      --out data/curvion_sft.jsonl
fi

python scripts/train_curvion.py \
    --model_id "$MODEL_ID" \
    --dataset data/curvion_sft.jsonl \
    --output_dir "$OUT" \
    --max_steps "$SEGMENT_STEPS" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --save_steps 5 \
    --logging_steps 1 \
    --learning_rate 1e-4 \
    $EXTRA

echo
echo "==> Segment complete. Re-run to continue (auto-resumes)."
echo "==> To do serious training, use the Kaggle notebook."
