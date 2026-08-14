"""
inference_test.py
=================

Quick sanity check: load the merged Curvion_AI (or base+adapter) and ask it a
cosmology question. Useful to verify a training segment before merging.

    python inference_test.py --model JaySc/Curvion_AI
    # or locally with an adapter:
    python inference_test.py --base google/gemma-3-4b-it \
        --adapter checkpoints/curvion-lora/final
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="JaySc/Curvion_AI",
                    help="HF model id of merged model to load.")
    ap.add_argument("--base", default=None,
                    help="If set, load this base and attach --adapter.")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--prompt", default=(
        "A Type Ia supernova has CMB-frame redshift z = 0.35 and SH0ES "
        "distance modulus mu = 41.0. Explain what this tells us about the "
        "expansion history of the universe."))
    ap.add_argument("--max_new_tokens", type=int, default=256)
    args = ap.parse_args()

    if args.base:
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(
            args.base, torch_dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(model, args.adapter)
        tok = AutoTokenizer.from_pretrained(args.base)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, device_map="auto")
        tok = AutoTokenizer.from_pretrained(args.model)

    messages = [{"role": "user", "content": args.prompt}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            inputs, max_new_tokens=args.max_new_tokens,
            do_sample=True, temperature=0.7, top_p=0.9)
    print(tok.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
