"""
prepare_dataset.py
==================

Turn the Pantheon+SH0ES supernova cosmology release into an instruction-tuning
dataset (JSONL) suitable for LoRA/QLoRA fine-tuning of Curvion_AI
(base: google/gemma-3-4b-it, the smallest Gemma-3 instruct model that runs on
free Kaggle GPUs and on a Galaxy S26 via Termux/MNN).

Why this dataset shape?
  - Curvion_AI is a *reasoning* model. Scientific reasoning is best taught
    with short, grounded instruction/response pairs rather than raw numbers.
  - Each row pairs a natural-language question (instruction) with a
    scientifically correct answer derived directly from the released data, so
    the model learns to reason about redshifts, distance moduli, the Hubble
    diagram, and cosmological parameters (Omega_m, H0, w) instead of
    hallucinating them.

The script is fully offline: it reads only the files shipped in
JaySce81/DataRelease. Run it once to build `data/curvion_sft.jsonl`.

Usage:
    python prepare_dataset.py \
        --data-root /workspace/JaySce81__DataRelease \
        --out data/curvion_sft.jsonl
"""

import argparse
import csv
import gzip
import json
import os
import random
from pathlib import Path

random.seed(42)

SURVEY_MAP = {
    "1": "SDSS", "4": "SNLS", "5": "CSP", "10": "DES", "15": "PS1MD",
    "18": "CNIa0.02", "50": "LOWZ/JRK07", "51": "LOSS1", "56": "SOUSA",
    "57": "LOSS2", "61": "CFA1", "62": "CFA2", "63": "CFA3S", "64": "CFA3K",
    "65": "CFA4p2", "66": "CFA4p3", "100": "HST", "101": "SNAP",
    "106": "CANDELS", "150": "FOUNDATION",
}


def _safe_float(x, default=None):
    try:
        v = float(x)
        if v == -999.0 or v == -9.0:
            return default
        return v
    except (TypeError, ValueError):
        return default


def load_pantheon_sh0es(path):
    """Return list of dicts for the 1701 SNe in Pantheon+SH0ES.dat."""
    rows = []
    with open(path, "r") as f:
        header = f.readline().split()
        for line in f:
            parts = line.split()
            if len(parts) < len(header):
                continue
            rec = dict(zip(header, parts))
            rows.append(rec)
    return rows


def load_chain(path_gz):
    """Return list of posterior samples (lists of floats) from a CosmoSIS chain."""
    samples = []
    opener = gzip.open if str(path_gz).endswith(".gz") else open
    with opener(path_gz, "rt") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue
            samples.append(vals)
    return samples


def fmt(x, nd=4):
    """Format a float for human-readable text."""
    if x is None:
        return "unknown"
    if abs(x) < 1e-4 and x != 0:
        return f"{x:.2e}"
    return f"{x:.{nd}f}"


def build_examples(sne, chains, data_root=None):
    """Construct instruction/response SFT examples from the data."""
    examples = []

    # --- Group 1: per-SN Hubble-diagram reasoning -------------------------
    # Teach the model the physical relationship between redshift and distance
    # modulus using real SNe, with a few randomly sampled objects.
    hubble_sne = [s for s in sne if _safe_float(s.get("zCMB")) is not None
                  and _safe_float(s.get("MU_SH0ES")) is not None]
    for s in random.sample(hubble_sne, min(200, len(hubble_sne))):
        z = _safe_float(s["zCMB"])
        mu = _safe_float(s["MU_SH0ES"])
        x1 = _safe_float(s.get("x1"))
        c = _safe_float(s.get("c"))
        sv = SURVEY_MAP.get(s.get("IDSURVEY", ""), s.get("IDSURVEY", "?"))
        instr = (
            f"A Type Ia supernova from the {sv} survey has CMB-frame redshift "
            f"z = {fmt(z)} and SALT2 light-curve parameters stretch x1 = {fmt(x1)} "
            f"and color c = {fmt(c)}. Its SH0ES-calibrated distance modulus is "
            f"mu = {fmt(mu)}. Explain what mu represents and why higher redshift "
            f"corresponds to larger mu."
        )
        resp = (
            f"The distance modulus mu = m - M = 5 log10(d_L / 10 pc), where d_L is "
            f"the luminosity distance. For this supernova mu = {fmt(mu)} mag at "
            f"z = {fmt(z)}, so it is farther than a nearby calibrator. In an "
            f"expanding universe, d_L grows with redshift, so mu increases with z: "
            f"the Hubble diagram mu(z) directly encodes the expansion history. The "
            f"SALT2 stretch x1 = {fmt(x1)} and color c = {fmt(c)} were used to "
            f"standardize the peak magnitude (Tripp relation) before computing mu, "
            f"which is why SNe Ia are useful cosmological standardizable candles."
        )
        examples.append({"instruction": instr, "response": resp})

    # --- Group 2: aggregate statistics / dataset size ----------------------
    n_total = len(sne)
    n_hf = sum(1 for s in sne if s.get("USED_IN_SH0ES_HF") == "1")
    n_cal = sum(1 for s in sne if s.get("IS_CALIBRATOR") == "1")
    z_vals = [_safe_float(s.get("zCMB")) for s in sne]
    z_vals = [z for z in z_vals if z is not None]
    z_min, z_max = min(z_vals), max(z_vals)

    examples.append({
        "instruction": "Summarize the Pantheon+SH0ES supernova sample used for "
                       "cosmological inference.",
        "response": (
            f"The Pantheon+SH0ES sample contains {n_total} Type Ia supernovae. "
            f"{n_hf} are used in the SH0ES Hubble-flow analysis and {n_cal} are "
            f"Cepheid-calibrator hosts that anchor the absolute magnitude. "
            f"CMB-frame redshifts span z = {fmt(z_min)} to {fmt(z_max)}. The "
            f"sample combines SNe Ia from surveys including SDSS, SNLS, CSP, DES, "
            f"PS1MD, HST, and the CfA/SOUSA low-z programs, providing the Hubble "
            f"diagram used to constrain H0, Omega_m, and the dark-energy equation "
            f"of state w."
        ),
    })

    # --- Group 3: cosmological parameter inference -------------------------
    # Pull posterior summaries from the CosmoSIS MCMC chains so the model learns
    # the actual best-fit cosmology from this dataset.
    chain_defs = {
        "FlatLambdaCDM": {
            "path": "Pantheon+_Data/5_COSMOLOGY/chains/Pantheon+SH0ES/"
                    "Pantheon+SH0ES_FlatLambdaCDM.txt.gz",
            "params": ["Omega_m", "H0", "M"],
        },
        "FlatwCDM": {
            "path": "Pantheon+_Data/5_COSMOLOGY/chains/Pantheon+SH0ES/"
                    "Pantheon+SH0ES_FlatwCDM.txt.gz",
            "params": ["Omega_m", "H0", "w", "M"],
        },
    }
    for name, cd in chain_defs.items():
        candidates = []
        if data_root is not None:
            candidates.append(Path(data_root) / cd["path"])
        candidates.append(Path(__file__).resolve().parent.parent / "DataRelease" / cd["path"])
        candidates.append(Path(cd["path"]))
        full = next((c for c in candidates if c.exists()), None)
        if full is None:
            continue
        samples = load_chain(full)
        if not samples:
            continue
        n_params = len(cd["params"])
        # CosmoSIS columns: varied params..., prior, posterior
        param_cols = [row[:n_params] for row in samples]
        means = [sum(col) / len(col) for col in zip(*param_cols)]
        desc = ", ".join(f"{p} = {fmt(m)}" for p, m in zip(cd["params"], means))
        instr = (
            f"What cosmological constraints does the Pantheon+SH0ES sample give in "
            f"a {name} model, and how were they obtained?"
        )
        resp = (
            f"Fitting the Pantheon+SH0ES Hubble diagram with an MCMC sampler "
            f"(CosmoSIS/emcee) in a {name} cosmology yields posterior means "
            f"approximately: {desc}. The fit uses the full stat+sys covariance "
            f"matrix (N=1701) and the Tripp standardized distance moduli; "
            f"Cepheid-calibrator hosts fix the absolute magnitude M and therefore "
            f"H0. Because these are mean posterior values, the full marginal "
            f"distributions should be consulted for credible intervals."
        )
        examples.append({"instruction": instr, "response": resp})

    # --- Group 4: methodology / reasoning concept cards -------------------
    concept_pairs = [
        ("What is the Tripp relation and why does it matter for cosmology?",
         "The Tripp relation standardizes Type Ia supernova peak B-band "
         "magnitudes: m_B^corr = m_B + alpha*x1 - beta*c - M, where x1 is the "
         "SALT2 stretch (light-curve width) and c is the color. After this "
         "correction, SNe Ia become standardizable candles: their residual "
         "magnitude scatter is ~0.13 mag, so the Hubble diagram mu(z) can be "
         "used to measure distances and constrain cosmological parameters "
         "like Omega_m, H0, and the dark-energy equation of state w."),
        ("Why must the full covariance matrix be used instead of per-object "
         "errors when fitting cosmology to Pantheon+?",
         "Pantheon+ provides both a STATONLY and a STAT+SYS covariance matrix. "
         "Off-diagonal elements encode shared systematic uncertainties "
         "(calibration, Milky Way extinction, peculiar velocities, selection, "
         "and intrinsic scatter correlations when the same SN appears in "
         "multiple surveys). Using only the diagonal errors ignores these "
         "correlations and biases the cosmological parameter uncertainties, "
         "often underestimating them. The CosmoSIS likelihood multiplies the "
         "data vector by the inverse of the full covariance, so the released "
         ".cov files must be loaded as an NxN matrix with N=1701."),
        ("How does the Hubble diagram constrain the Hubble constant H0?",
         "The distance modulus mu = 5 log10(d_L) - 5 depends on the luminosity "
         "distance d_L(z), which depends on H0 and the cosmology. The shape of "
         "mu(z) at z>0.01 fixes the relative expansion (Omega_m, w), while the "
         "absolute scale is set by the Cepheid-calibrator hosts whose absolute "
         "distances are known. Combining the calibrated absolute magnitude M "
         "with the Hubble-flow SNe yields H0; this is the SH0ES route to the "
         "local Hubble constant, which can be compared to the CMB-inferred "
         "value to test the Hubble tension."),
    ]
    for q, a in concept_pairs:
        examples.append({"instruction": q, "response": a})

    random.shuffle(examples)
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True,
                    help="Path to the JaySce81/DataRelease checkout.")
    ap.add_argument("--out", default="data/curvion_sft.jsonl",
                    help="Output JSONL path.")
    args = ap.parse_args()

    root = Path(args.data_root)
    dat_path = root / "Pantheon+_Data" / "4_DISTANCES_AND_COVAR" / "Pantheon+SH0ES.dat"
    if not dat_path.exists():
        raise SystemExit(f"Could not find Pantheon+SH0ES.dat at {dat_path}")

    print(f"Loading {dat_path} ...")
    sne = load_pantheon_sh0es(dat_path)
    print(f"  loaded {len(sne)} SNe")

    # chains are discovered relative to the data root as well
    chains_dir = root / "Pantheon+_Data" / "5_COSMOLOGY" / "chains"
    chains = {}
    if chains_dir.exists():
        for p in chains_dir.rglob("*.txt.gz"):
            chains[p.name] = load_chain(p)

    examples = build_examples(sne, chains, data_root=root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Wrote {len(examples)} examples -> {out_path}")


if __name__ == "__main__":
    main()
