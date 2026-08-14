"""
train_curvion.py
================

LoRA / QLoRA fine-tuning for Curvion_AI with **segmented training + resume**.

This is designed for limited, intermittent compute (free Kaggle sessions, a
Galaxy S26). Key properties:

  * Resumable: every `save_steps` it writes a checkpoint to `output_dir`.
    If the run is interrupted (session timeout, battery, etc.) you simply
    re-run the same command and it continues from the latest checkpoint.
  * Segment control: `--max_steps` sets the size of one segment. Set it low
    (e.g. 200) so a single Kaggle 9h session / phone charge completes it.
  * QLoRA by default (4-bit) so a 4B model fits in ~6 GB VRAM. Pass
    `--no-4bit` to use bf16 LoRA if you have a bigger GPU.
  * Streams the base model from Hugging Face; only the LoRA adapter is saved
    locally, so disk usage stays small.

The base model defaults to `google/gemma-3-4b-it`, the smallest Gemma-3
instruct model. Curvion_AI's card lists a 12B base, but 12B is impractical on
free Kaggle and on a phone; 4B-it preserves the Gemma instruct behavior and is
the realistic target for incremental training. See README for how to switch to
a larger base if you obtain a better GPU.

Usage (Kaggle GPU):
    pip install -q transformers peft accelerate bitsandbytes datasets
    python train_curvion.py \
        --model_id google/gemma-3-4b-it \
        --dataset data/curvion_sft.jsonl \
        --output_dir checkpoints/curvion-lora \
        --max_steps 200 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 8

Resume (just re-run the same command). To train a further segment after a
completed run, increase `--max_steps` and re-run.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)


# Gemma models train well with these LoRA targets.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                 "gate_proj", "up_proj", "down_proj"]


def load_sft_jsonl(path: str) -> Dataset:
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return Dataset.from_list(rows)


def format_example(example, tokenizer, max_len=1024):
    """Pack instruction + response into the model's chat template, with the
    loss masked to the response only."""
    messages = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    # full prompt (what we want the model to learn to continue)
    full = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False)
    # prompt-only (for masking)
    prompt_messages = [{"role": "user", "content": example["instruction"]}]
    prompt = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True)

    full_ids = tokenizer(full, truncation=True, max_length=max_len,
                         add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, truncation=True, max_length=max_len,
                           add_special_tokens=False)["input_ids"]

    labels = list(full_ids)
    # mask the prompt portion so loss is computed only on the response
    prompt_len = len(prompt_ids)
    if prompt_len > len(labels):
        prompt_len = len(labels)
    for i in range(prompt_len):
        labels[i] = -100

    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": [1] * len(full_ids),
    }


class ResumeCallback(TrainerCallback):
    """Print a clear marker when resuming from a checkpoint."""

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step > 0:
            print(f"\n[resume] Continuing training from step {state.global_step}\n")


def build_model(model_id: str, use_4bit: bool):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = None
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",  # Gemma on Kaggle GPUs prefers eager
    )

    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="google/gemma-3-4b-it")
    ap.add_argument("--dataset", default="data/curvion_sft.jsonl")
    ap.add_argument("--output_dir", default="checkpoints/curvion-lora")
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--per_device_train_batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=8)
    ap.add_argument("--learning_rate", type=float, default=2e-4)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--logging_steps", type=int, default=10)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--no-4bit", action="store_true",
                    help="Disable 4-bit QLoRA (use bf16 LoRA; needs more VRAM).")
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    args = ap.parse_args()

    use_4bit = not args.no_4bit
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading dataset: {args.dataset}")
    raw = load_sft_jsonl(args.dataset)
    print(f"  {len(raw)} examples")

    print(f"Building model: {args.model_id} (4bit={use_4bit})")
    model, tokenizer = build_model(args.model_id, use_4bit)

    print("Tokenizing ...")
    train_ds = raw.map(
        lambda ex: format_example(ex, tokenizer, args.max_len),
        remove_columns=raw.column_names,
    )

    # collator that pads dynamically to the longest in the batch
    def collate(batch):
        max_l = max(len(b["input_ids"]) for b in batch)
        pad_id = tokenizer.pad_token_id
        input_ids, labels, attn = [], [], []
        for b in batch:
            n = len(b["input_ids"])
            pad_n = max_l - n
            input_ids.append(b["input_ids"] + [pad_id] * pad_n)
            labels.append(b["labels"] + [-100] * pad_n)
            attn.append(b["attention_mask"] + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }

    targs = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=1,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="none",
        # resume automatically from the latest checkpoint in output_dir
        resume_from_checkpoint=True,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=collate,
        callbacks=[ResumeCallback()],
    )

    print("\nStarting / resuming training ...\n")
    trainer.train()

    # save final adapter + tokenizer
    final_dir = os.path.join(args.output_dir, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\nSaved final adapter -> {final_dir}")
    print("Next segment: re-run this same command (it resumes automatically).")


if __name__ == "__main__":
    main()
