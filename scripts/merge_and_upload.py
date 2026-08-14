"""
merge_and_upload.py
===================

After QLoRA training, the LoRA adapter must be merged into the base model and
uploaded to the Hugging Face Hub as a new revision of Curvion_AI.

Run this on a machine with enough RAM/VRAM to hold the full (unquantized) base
model in bf16 — e.g. a Kaggle GPU session, NOT on the phone.

    pip install -q transformers peft accelerate huggingface_hub
    huggingface-cli login   # use a token with write access to JaySc/Curvion_AI
    python merge_and_upload.py \
        --base_model google/gemma-3-4b-it \
        --adapter checkpoints/curvion-lora/final \
        --repo_id JaySc/Curvion_AI
"""

import argparse
import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="google/gemma-3-4b-it")
    ap.add_argument("--adapter", required=True,
                    help="Path to the saved LoRA adapter (final/).")
    ap.add_argument("--repo_id", default="JaySc/Curvion_AI")
    args = ap.parse_args()

    print(f"Loading base model {args.base_model} in bf16 ...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="cpu")
    tok = AutoTokenizer.from_pretrained(args.base_model)

    print(f"Loading adapter {args.adapter} ...")
    model = PeftModel.from_pretrained(base, args.adapter)
    print("Merging adapter into base weights ...")
    model = model.merge_and_unload()

    local_dir = "merged_model"
    print(f"Saving merged model locally -> {local_dir}")
    model.save_pretrained(local_dir, safe_serialization=True)
    tok.save_pretrained(local_dir)

    print(f"Uploading to the Hub as {args.repo_id} ...")
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, exist_ok=True)
    api.upload_folder(folder_path=local_dir, repo_id=args.repo_id,
                      repo_type="model")
    print("Done. Verify at https://huggingface.co/" + args.repo_id)


if __name__ == "__main__":
    main()
