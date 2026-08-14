# Curvion_AI — Training Pipeline

Resumable, segmented fine-tuning for **Curvion_AI** (base: Google Gemma-3) toward
a cosmology/astrophysics/physics reasoning assistant, using the
[Pantheon+SH0ES](https://github.com/JaySce81/DataRelease) Type Ia supernova
release as the grounding data.

This repo is built for **limited, intermittent compute**: free Kaggle GPU
sessions and a Samsung Galaxy S26 (Termux). Training proceeds in small segments
that **auto-resume** from the last checkpoint, so you can do a little each
session and accumulate progress over days.

---

## What's here

```
curvion-ai-training/
├── scripts/
│   ├── prepare_dataset.py    # Pantheon+SH0ES -> instruction JSONL
│   ├── train_curvion.py      # QLoRA training (resumable, segmented)
│   ├── merge_and_upload.py   # merge LoRA adapter into base + push to HF
│   └── inference_test.py     # quick sanity-check generation
├── notebooks/
│   └── curvion_kaggle_train.ipynb   # step-by-step Kaggle notebook
├── termux/
│   ├── termux_setup.sh       # one-time Termux install on the S26
│   └── termux_micro_train.sh# on-device micro training segment
├── data/                     # generated dataset (gitignored after build)
└── README.md
```

## Approach in one paragraph

Curvion_AI is a reasoning model, so we teach it with **grounded
instruction/response pairs** derived from the real Pantheon+SH0ES data
(per-supernova Hubble-diagram reasoning, sample statistics, cosmological
posterior means from the released MCMC chains, and concept cards). We
fine-tune with **QLoRA (4-bit)** on the smallest Gemma-3 instruct model,
saving only a tiny LoRA adapter each segment. The adapter auto-resumes, so
progress survives session timeouts. When you've done several segments you
merge the adapter back into the base and upload a new revision to
`JaySc/Curvion_AI`.

> **Why Gemma-3-4b-it and not the 12B listed on the model card?** 12B is not
> trainable on free Kaggle (12-16 GB VRAM) and not usable on a phone. 4b-it
> preserves Gemma-3 instruct behavior and is the realistic target for
> incremental, low-budget training. The pipeline is base-model-agnostic: if
> you get a 24 GB+ GPU, change `--model_id google/gemma-3-12b-it` and
> everything else works unchanged.

---

## Quick start (Kaggle — recommended path)

1. Open `notebooks/curvion_kaggle_train.ipynb` in Kaggle
   (kaggle.com → Create → New Notebook → File → Import Notebook, paste the
   URL or upload the file).
2. Settings → **Accelerator = GPU T4 x2**, **Internet = On**.
3. Run cells 1 → 6. Cell 5 trains **one segment** and resumes automatically.
4. Each Kaggle session, re-run cell 5 with a larger `SEGMENT_STEPS`. The model
   continues from the latest checkpoint (kept in `/kaggle/working` output).
5. After several segments, run cell 7 to merge + upload to `JaySc/Curvion_AI`.

Detailed steps in [STEP-BY-STEP](#step-by-step-kaggle) below.

---

## STEP-BY-STEP: Kaggle

### 0. Prerequisites
- A Kaggle account (free). Kaggle gives ~30 h/week GPU.
- A Hugging Face account + token with **write** access to `JaySc/Curvion_AI`
  (https://huggingface.co/settings/tokens).
- Accept the Gemma license at https://huggingface.co/google/gemma-3-4b-it
  (click "Agree and access repository").

### 1. Import the notebook
In Kaggle: **Create → New Notebook → File → Import Notebook**, upload
`notebooks/curvion_kaggle_train.ipynb`.

### 2. Configure the session
Right panel:
- **Accelerator**: `GPU T4 x2` (or `P100`).
- **Internet**: `On` (needed to download Gemma and to upload).

### 3. Add your HF token as a secret
**Add-ons → Secrets → Add Secret**, name `HF_TOKEN`, paste your token.
Cell 4 reads it automatically.

### 4. Install deps (cell 1)
Installs `transformers`, `peft`, `accelerate`, `bitsandbytes`, `datasets`.
Restart the kernel if Kaggle prompts.

### 5. Clone repos + build dataset (cells 2–3)
Clones `JaySce81/curvion-ai-training` and `JaySce81/DataRelease`, then runs
`prepare_dataset.py` to produce `data/curvion_sft.jsonl` (~200 examples).

### 6. Train a segment (cell 5)
```python
SEGMENT_STEPS = 200
```
Run the cell. On a T4 with batch=1, grad_accum=8, this is ~25 optimizer steps
and finishes in minutes. **Re-running resumes** from the last checkpoint in
`/kaggle/working/checkpoints/curvion-lora`.

How segmented training works:
- `--max_steps` = total steps to *reach* this session. Because
  `resume_from_checkpoint=True`, if you already have 200 steps done and you
  set `SEGMENT_STEPS=400`, training runs steps 200→400. So to add a segment,
  **increase `SEGMENT_STEPS`** and re-run.
- `--save_steps=50` writes a checkpoint every 50 steps; only the last 3 are
  kept (`save_total_limit=3`).

### 7. Persist checkpoints (cell 6)
Kaggle wipes `/kaggle/working` between sessions unless you keep it as output.
Cell 6 copies the adapter into `/kaggle/working/curvion-lora-backup`. On the
**next** session, run the restore line (commented in the cell) before cell 5:
```python
shutil.copytree('/kaggle/working/curvion-lora-backup', OUT)
```
> Alternative: after each session, **Commit** the notebook (top right →
> Commit). Kaggle then saves the full `/kaggle/working` tree as a versioned
> output you can re-attach next time via **Add Data → Notebook Output**.

### 8. Merge + upload (cell 7) — only after a few segments
```python
!python scripts/merge_and_upload.py \
    --base_model google/gemma-3-4b-it \
    --adapter /kaggle/working/checkpoints/curvion-lora/final \
    --repo_id JaySc/Curvion_AI
```
This merges the LoRA adapter into the base model in bf16 and pushes a new
revision to the Hub. Verify at https://huggingface.co/JaySc/Curvion_AI.

### 9. Sanity check (cell 8)
Loads the adapter and generates a cosmology answer so you can eyeball quality
before merging.

---

## STEP-BY-STEP: Samsung Galaxy S26 (Termux)

### Realistic role of the phone
An S26 has ~12-16 GB RAM and an ARM GPU with **no CUDA**. Full transformer
fine-tuning is impractical on-device. The phone is great for:
- **dataset preparation** (runs fully on-device),
- **checkpoint management / git sync**,
- **inference** of small quantized models (via `llama.cpp`/`MNN`, separate from
  this repo).

For actual training, use the Kaggle notebook. The phone micro-train script is
provided for testing but will be slow (minutes per optimizer step).

### 1. Install Termux
From F-Droid (the Play Store version is deprecated):
https://f-droid.org/packages/com.termux/
Open Termux.

### 2. One-time setup
```bash
pkg update -y && pkg upgrade -y
pkg install git
git clone https://github.com/JaySce81/curvion-ai-training.git
git clone https://github.com/JaySce81/DataRelease.git
cd curvion-ai-training
bash termux/termux_setup.sh
```
This installs a CPU-only Python ML stack. It can take 10-20 min.

### 3. Build the dataset on-device
```bash
python scripts/prepare_dataset.py \
    --data-root ../DataRelease \
    --out data/curvion_sft.jsonl
```
You now have `data/curvion_sft.jsonl`. Commit it or push it to Kaggle
datasets so the Kaggle notebook can use the phone-prepared data.

### 4. (Optional) On-device micro training segment
```bash
SEGMENT_STEPS=10 bash termux/termux_micro_train.sh
```
Runs 10 steps of CPU fp32 LoRA on Gemma-3-4b-it. **Expect this to be very
slow and memory-heavy** — useful only to confirm the pipeline runs. Re-run to
resume. Prefer Kaggle for real progress.

### 5. Inference of a quantized Curvion on the phone (recommended use)
After you merge + upload from Kaggle, run the quantized GGUF on-device:
```bash
pkg install llama
# download the GGUF from your HF repo, then:
llama-server -m curvion.gguf -c 2048
```
This lets you chat with the trained model on the S26 without training it there.

---

## Dataset details

`prepare_dataset.py` reads only files shipped in `JaySce81/DataRelease`:

| Source file | Used for |
|---|---|
| `Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat` | 1701 SNe: redshift, distance modulus, SALT2 x1/c, survey |
| `Pantheon+_Data/5_COSMOLOGY/chains/Pantheon+SH0ES/Pantheon+SH0ES_FlatLambdaCDM.txt.gz` | posterior means (Omega_m, H0, M) |
| `Pantheon+_Data/5_COSMOLOGY/chains/Pantheon+SH0ES/Pantheon+SH0ES_FlatwCDM.txt.gz` | posterior means (Omega_m, H0, w, M) |

Example types produced:
1. **Per-SN Hubble-diagram reasoning** (200 rows) — given z, x1, c, mu, explain
   what mu means and why it grows with redshift.
2. **Sample summary** — total count, Hubble-flow subset, calibrators, redshift range.
3. **Cosmology posteriors** — best-fit Omega_m/H0/w from the released MCMC chains.
4. **Concept cards** — Tripp relation, why the full covariance matrix is required,
   how the Hubble diagram constrains H0.

All numeric values are pulled directly from the data release so the model is
taught scientifically correct facts.

---

## Tuning knobs

| Flag / var | Default | Effect |
|---|---|---|
| `--max_steps` / `SEGMENT_STEPS` | 200 | steps per session target; increase to extend |
| `--learning_rate` | 2e-4 | LoRA can take a high LR; lower (1e-4) if loss spikes |
| `r` / `lora_alpha` in `train_curvion.py` | 16 / 32 | adapter capacity; raise to 32/64 for more expressivity |
| `--save_steps` | 50 | checkpoint frequency; smaller = safer resume |
| `--max_len` | 1024 | max tokens per example |

---

## Verification commands (run in the repo)

```bash
# 1. Build dataset (offline, deterministic)
python scripts/prepare_dataset.py --data-root /path/to/DataRelease --out data/curvion_sft.jsonl
wc -l data/curvion_sft.jsonl          # expect ~204 lines
head -1 data/curvion_sft.jsonl | python -m json.tool

# 2. Train one tiny segment (CPU smoke test, no GPU needed, very slow)
python scripts/train_curvion.py --max_steps 2 --save_steps 1 --logging_steps 1 \
    --model_id google/gemma-3-4b-it --dataset data/curvion_sft.jsonl \
    --output_dir checkpoints/smoke --no-4bit

# 3. Inference test (needs GPU or patience)
python scripts/inference_test.py --base google/gemma-3-4b-it \
    --adapter checkpoints/smoke/final
```

---

## Troubleshooting

- **`KeyError: 'gemma'` / unknown model** → `transformers` too old; the
  notebook pins `4.51.3`; if Gemma-3 isn't supported, run the second pip line
  (git main) in cell 1.
- **OOM on Kaggle** → set `per_device_train_batch_size 1`, increase
  `gradient_accumulation_steps`, keep `--max_len 1024`.
- **Checkpoint not resuming** → ensure `output_dir` is the same path and
  contains `checkpoint-*` dirs; on Kaggle restore from the backup (cell 6).
- **bitsandbytes import error on aarch64 (phone)** → expected; the Termux
  script falls back to fp32 LoRA (`--no-4bit`). Use Kaggle for 4-bit.
- **HF upload 403** → token lacks write scope, or you haven't accepted the
  Gemma license on your HF account.

---

## License & attribution

- Base model: Google Gemma-3, under Gemma Terms of Use.
- Training data: Pantheon+SH0ES (Scolnic et al. 2022, arXiv:2202.04077;
  Riess et al. 2022, arXiv:2112.04510), released by JaySce81/DataRelease.
- This pipeline code: see repository license.
