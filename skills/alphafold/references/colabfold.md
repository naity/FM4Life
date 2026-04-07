# ColabFold Reference

ColabFold is the practical way to run AlphaFold2 without a 2.62 TB database. It uses the MMseqs2 API server for fast MSA generation and runs AlphaFold2 (or ESMFold) locally.

**GitHub:** https://github.com/sokrypton/ColabFold  
**Paper:** Mirdita et al., Nature Methods 2022 — https://doi.org/10.1038/s41592-022-01488-1

---

## Installation Options

### Option A: pip install (simplest)

```bash
pip install "colabfold[alphafold]"

# Or without JAX (for CPU-only, very slow):
pip install "colabfold[alphafold-without-jax]"

# Then install JAX with GPU:
pip install "jax[cuda12]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

### Option B: LocalColabFold (recommended for persistent installs)

A fully self-contained installer that handles all dependencies including CUDA:

```bash
# Linux
wget https://raw.githubusercontent.com/YoshitakaMo/localcolabfold/main/install_colabbatch_linux.sh
bash install_colabbatch_linux.sh

# After install, add to PATH:
export PATH="/path/to/localcolabfold/colabfold-conda/bin:$PATH"
```

### Option C: Google Colab

No install needed. Open the official notebook:  
https://colab.research.google.com/github/sokrypton/ColabFold/blob/main/AlphaFold2.ipynb

---

## Basic Usage

```bash
# Single sequence or batch FASTA → output directory
colabfold_batch input.fasta output_dir/

# The FASTA can contain multiple sequences for batch processing
# Each sequence gets its own subdirectory under output_dir/
```

---

## Input Formats

### Monomer

```fasta
>protein_name
MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGD
```

### Complex / multimer

Separate chains with `:` in a single sequence (ColabFold syntax):
```fasta
>complex_name
MKTAYIAKQRQISFVK:AGLIVHSPQWFYK
```

Or as multiple FASTA entries (all sequences in the file form a complex):
```fasta
>chainA
MKTAYIAKQRQISFVK
>chainB
AGLIVHSPQWFYK
```

---

## Key Run Options

```bash
colabfold_batch input.fasta output_dir/ \
  --model-type alphafold2_multimer_v3 \  # multimer model
  --num-recycle 3 \                       # recycles (default 3, more = slower + better)
  --recycle-early-stop-tolerance 0.5 \   # stop early if structure converges
  --num-models 5 \                        # how many models to run (default 5)
  --rank auto \                           # ranking metric: auto, plddt, ptm, multimer
  --pair-mode unpaired_paired \          # MSA pairing for multimers
  --templates \                           # use PDB templates (slower, more accurate)
  --custom-template-path /path/to/pdbs \ # use your own templates
  --amber \                               # run Amber relaxation (slower)
  --use-gpu-relax                         # run Amber relaxation on GPU
```

### Model types

| `--model-type` | Use for |
|---|---|
| `alphafold2` | Single chain (default) |
| `alphafold2_multimer_v3` | Protein complexes |
| `alphafold2_ptm` | Adds pTM/PAE outputs for monomers |
| `esmfold` | Fast, no MSA, less accurate |

---

## Output Structure

```
output_dir/
└── <sequence_name>/
    ├── <name>_unrelaxed_rank_001_*.pdb   ← best model
    ├── <name>_unrelaxed_rank_002_*.pdb   ← second best, etc.
    ├── <name>_pae_plot_rank_001_*.png    ← PAE visualization
    ├── <name>_coverage.png               ← MSA depth visualization
    ├── <name>_predicted_aligned_error_v1.json  ← PAE data
    └── <name>_scores_rank_001_*.json     ← pLDDT and other scores per model
```

ColabFold ranks by model confidence and names files accordingly (`rank_001` = best).

---

## Scores JSON Format

```python
import json

with open("output_dir/name/name_scores_rank_001_alphafold2_ptm_model_1_seed_000.json") as f:
    scores = json.load(f)

# Per-residue pLDDT
plddt = scores["plddt"]            # list of floats, length = seq_len
mean_plddt = sum(plddt) / len(plddt)

# PAE matrix (if ptm model)
pae = scores.get("pae")            # nested list (N, N), None if not ptm model
ptm = scores.get("ptm")            # scalar, 0–1
iptm = scores.get("iptm")          # scalar, 0–1, only for multimers
```

---

## MSA Customization

### Use a custom MSA (skip MMseqs2 server)

```bash
# Provide your own .a3m file
colabfold_batch custom.a3m output_dir/
```

The `.a3m` format: first entry is query, subsequent entries are MSA hits (full or gapped).

### Local MMseqs2 database (avoid API rate limits)

```bash
# Set up a local ColabFold database
colabfold_envdb <download_dir>

# Then run with local database
colabfold_batch input.fasta output_dir/ --local-database <download_dir>
```

---

## Performance Tips

- **Speed:** `--num-recycle 1` is 3× faster with modest accuracy drop; use for rapid screening
- **Memory:** for long sequences (>1000 aa) use `--chunk-size 128` to reduce peak GPU memory
- **Batch throughput:** feed all sequences in one FASTA; ColabFold batches MSA lookups efficiently
- **Templates:** add `--templates` for improved accuracy on sequences with PDB homologs

---

## Multimer Confidence Metrics

For complexes, the key metric is `iptm` (interface pTM), not just pLDDT:

| Metric | What it measures | Good threshold |
|---|---|---|
| pLDDT | Per-residue local confidence | > 70 per chain |
| pTM | Global fold confidence | > 0.5 |
| iptm | Interface confidence | > 0.6 |
| Combined ranking score | `0.8 × iptm + 0.2 × ptm` | Higher = better |

---

## ColabFold vs Local AF2

| | ColabFold | Local AF2 |
|---|---|---|
| Setup | Minutes | Hours + 3TB disk |
| MSA speed | Fast (API, ~1–5 min) | Slower (local search) |
| Accuracy | Slightly lower (faster MSA) | Reference accuracy |
| Templates | Optional (uses PDB) | Full template search |
| Offline | No (needs API) | Yes (after setup) |
| HPC clusters | Yes (LocalColabFold) | Yes (Docker/Singularity) |
