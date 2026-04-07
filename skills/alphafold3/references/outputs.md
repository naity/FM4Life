# AlphaFold 3 Output Parsing Reference

AF3 outputs **mmCIF files** (not PDB) and JSON confidence files. The key structural output is `<job_name>_model.cif` (best prediction by `ranking_score`).

---

## Output Directory Structure

```
<job_name>/
├── <job_name>_model.cif                    ← best prediction (top ranking_score)
├── <job_name>_confidences.json             ← confidence arrays for best model
├── <job_name>_summary_confidences.json     ← summary metrics for best model
├── <job_name>_ranking_scores.csv           ← ranking_score for all predictions
├── <job_name>_data.json                    ← input with embedded MSAs (reusable)
├── seed-1_sample-0/
│   ├── <job_name>_model.cif
│   ├── <job_name>_confidences.json
│   └── <job_name>_summary_confidences.json
├── seed-1_sample-1/ ...
└── seed-1_sample-4/ ...
```

With 3 seeds: 15 total predictions (3 seeds × 5 samples). The top-level files are copies of the best-ranked prediction.

---

## Reading the mmCIF Structure

AF3 uses mmCIF format. Install `gemmi` (recommended) or `biopython` for parsing.

### With gemmi (recommended)

```python
import gemmi
import numpy as np

structure = gemmi.read_structure("job_name_model.cif")
model = structure[0]

# Iterate over chains and residues
for chain in model:
    for residue in chain:
        for atom in residue:
            x, y, z = atom.pos.x, atom.pos.y, atom.pos.z
            b_factor = atom.b_iso   # pLDDT stored in B-factor
            print(f"{chain.name} {residue.name} {residue.seqid} {atom.name}: pLDDT={b_factor:.1f}")

# Extract all Cα coordinates (proteins only)
ca_coords = []
for chain in model:
    for residue in chain:
        if residue.entity_type == gemmi.EntityType.Polymer:
            ca = residue.find_atom("CA", "\0")
            if ca:
                ca_coords.append([ca.pos.x, ca.pos.y, ca.pos.z])

ca_coords = np.array(ca_coords)
```

### With Biopython

```python
from Bio.PDB import MMCIFParser
import numpy as np

parser = MMCIFParser(QUIET=True)
structure = parser.get_structure("model", "job_name_model.cif")
model = structure[0]

# Per-residue pLDDT (from CA B-factor, proteins only)
plddt_per_residue = {}
for chain in model:
    for residue in chain:
        if "CA" in residue:
            plddt_per_residue[(chain.id, residue.id[1])] = residue["CA"].get_bfactor()

mean_plddt = np.mean(list(plddt_per_residue.values()))
print(f"Mean pLDDT: {mean_plddt:.1f}")
```

**Note:** In AF3, pLDDT is per-atom (not per-residue like AF2). All atoms of a residue typically have the same pLDDT. The B-factor column stores pLDDT for all atom types (protein, DNA, RNA, ligand).

### Convert mmCIF to PDB (for downstream tools)

```python
import gemmi

structure = gemmi.read_structure("job_name_model.cif")
structure.write_pdb("job_name_model.pdb")
```

**Warning:** PDB format has chain ID length limits and may truncate large complexes. Use mmCIF for large systems.

---

## Confidence JSON

The `_confidences.json` file contains full per-atom and per-residue confidence arrays.

```python
import json
import numpy as np

with open("job_name_confidences.json") as f:
    conf = json.load(f)

print(conf.keys())
# dict_keys(['atom_chain_ids', 'atom_plddts', 'contact_probs', 'pae',
#            'token_chain_ids', 'token_res_ids', 'chain_pair_pae_min',
#            'chain_pair_iptm', 'fraction_disordered', 'has_clash',
#            'iptm', 'ptm', 'ranking_score'])
```

### Per-Atom pLDDT

```python
# atom_plddts: list of per-atom pLDDT, parallel to atoms in mmCIF
atom_plddts = np.array(conf["atom_plddts"])  # shape: (N_atoms,)
atom_chain_ids = conf["atom_chain_ids"]       # list of chain IDs, len N_atoms

# Mean pLDDT per chain
from collections import defaultdict
chain_plddts = defaultdict(list)
for chain_id, plddt in zip(atom_chain_ids, atom_plddts):
    chain_plddts[chain_id].append(plddt)

for chain_id, plddts in sorted(chain_plddts.items()):
    print(f"Chain {chain_id}: mean pLDDT = {np.mean(plddts):.1f}")
```

pLDDT thresholds:
| pLDDT | Confidence | Interpretation |
|---|---|---|
| 90–100 | Very high | Reliable backbone and sidechains |
| 70–90 | High | Good backbone, sidechains less reliable |
| 50–70 | Low | Topology may be correct, details uncertain |
| < 50 | Very low | Likely disordered or no reliable structure |

### PAE (Predicted Aligned Error)

```python
# pae: N_tokens × N_tokens matrix, in Angstroms
# "tokens" are residues for protein/RNA/DNA, atoms for ligands
pae = np.array(conf["pae"])  # shape: (N_tokens, N_tokens)

token_chain_ids = conf["token_chain_ids"]
token_res_ids = conf["token_res_ids"]

# PAE between chain A (protein) and chain B (ligand)
# Find token indices for each chain
chain_A_idx = [i for i, c in enumerate(token_chain_ids) if c == "A"]
chain_B_idx = [i for i, c in enumerate(token_chain_ids) if c == "B"]

pae_AB = pae[np.ix_(chain_A_idx, chain_B_idx)]
print(f"Mean inter-chain PAE (A→B): {pae_AB.mean():.2f} Å")
```

Low PAE = high confidence in the relative positioning of those tokens. The `chain_pair_pae_min` metric takes the minimum PAE across all token pairs between two chains (a stricter interface confidence measure).

### Interface Confidence (ipTM)

```python
# Scalar: overall interface confidence across all chain pairs
iptm = conf["iptm"]            # 0–1, >0.8 high confidence, <0.6 failed
ptm = conf["ptm"]              # 0–1, global fold confidence
ranking_score = conf["ranking_score"]  # 0.8*iptm + 0.2*ptm + 0.5*disorder - 100*clash
has_clash = conf["has_clash"]  # bool: steric clashes in the model

# Per-chain-pair ipTM matrix
chain_pair_iptm = np.array(conf["chain_pair_iptm"])  # M×M, M = number of chains
```

### Contact Probabilities

```python
# contact_probs: probability that two tokens are within 8Å
contact_probs = np.array(conf["contact_probs"])  # shape: (N_tokens, N_tokens)

# High-confidence protein-ligand contacts
threshold = 0.5
for i in chain_A_idx:
    for j in chain_B_idx:
        if contact_probs[i, j] > threshold:
            res_A = token_res_ids[i]
            res_B = token_res_ids[j]
            print(f"Contact: Chain A res {res_A} — Chain B atom {res_B} "
                  f"(prob={contact_probs[i, j]:.2f})")
```

---

## Summary Confidences JSON

The `_summary_confidences.json` file contains scalar metrics only — useful for ranking and filtering without loading full arrays:

```python
import json

with open("job_name_summary_confidences.json") as f:
    summary = json.load(f)

# Example content:
# {
#   "fraction_disordered": 0.12,
#   "has_clash": false,
#   "iptm": 0.84,
#   "ptm": 0.79,
#   "ranking_score": 0.883,
#   "chain_pair_iptm": [[1.0, 0.84], [0.84, 1.0]],
#   "chain_pair_pae_min": [[0.8, 4.2], [4.2, 1.1]]
# }

print(f"ipTM: {summary['iptm']:.3f}")
print(f"pTM: {summary['ptm']:.3f}")
print(f"Ranking score: {summary['ranking_score']:.3f}")
print(f"Has clash: {summary['has_clash']}")
```

---

## Ranking Scores CSV

```python
import pandas as pd

df = pd.read_csv("job_name_ranking_scores.csv")
print(df.head())
# seed  sample  ranking_score
#    1       0       0.883
#    1       1       0.841
#    ...

# Best prediction
best = df.loc[df["ranking_score"].idxmax()]
print(f"Best: seed={best['seed']}, sample={best['sample']}, score={best['ranking_score']:.3f}")
```

**Ranking score formula:**
```
ranking_score = 0.8 × iptm + 0.2 × ptm + 0.5 × fraction_disordered − 100 × has_clash
```

`has_clash` (a boolean cast to 0/1) penalizes predictions with steric clashes by 100 points, effectively eliminating them from consideration.

---

## Embeddings

AF3 optionally outputs internal embeddings (requires `--save_embeddings=true`):

```
seed-1_sample-0/
├── <job_name>_model.cif
├── <job_name>_confidences.json
└── embeddings/
    ├── single_embeddings.npy   ← per-token, shape (N_tokens, 384)
    └── pair_embeddings.npy     ← per-token-pair, shape (N_tokens, N_tokens, 128)
```

```python
import numpy as np

single = np.load("seed-1_sample-0/embeddings/single_embeddings.npy")
pair = np.load("seed-1_sample-0/embeddings/pair_embeddings.npy")

print(f"Single embeddings: {single.shape}")  # (N_tokens, 384)
print(f"Pair embeddings: {pair.shape}")       # (N_tokens, N_tokens, 128)

# Token order matches token_chain_ids / token_res_ids in confidences.json
# Load token mapping from confidence JSON
with open("seed-1_sample-0/job_name_confidences.json") as f:
    conf = json.load(f)
token_chain_ids = conf["token_chain_ids"]

# Extract chain A embeddings
chain_A_idx = [i for i, c in enumerate(token_chain_ids) if c == "A"]
chain_A_embeddings = single[chain_A_idx]   # (n_chain_A_tokens, 384)
```

Embeddings are not produced by default. Enable with the `--save_embeddings` flag when running inference.

---

## Complete Parsing Example

```python
"""Parse AF3 output directory: extract pLDDT, ipTM, PAE, and top contacts."""
import json
from pathlib import Path
import numpy as np
import gemmi


def parse_af3_output(output_dir: str | Path) -> dict:
    """
    Parse AF3 output directory. Returns dict with all confidence metrics
    and a gemmi Structure object.

    Args:
        output_dir: Path to the job output directory (contains *_model.cif)

    Returns:
        Dict with keys: structure, iptm, ptm, ranking_score, has_clash,
                       atom_plddts, pae, contact_probs, chain_ids
    """
    output_dir = Path(output_dir)

    # Find files
    cif_files = list(output_dir.glob("*_model.cif"))
    if not cif_files:
        raise FileNotFoundError(f"No *_model.cif in {output_dir}")
    cif_path = cif_files[0]

    job_name = cif_path.stem.replace("_model", "")
    conf_path = output_dir / f"{job_name}_confidences.json"
    summary_path = output_dir / f"{job_name}_summary_confidences.json"

    # Load structure
    structure = gemmi.read_structure(str(cif_path))

    # Load confidence data
    with open(conf_path) as f:
        conf = json.load(f)
    with open(summary_path) as f:
        summary = json.load(f)

    atom_plddts = np.array(conf["atom_plddts"])
    pae = np.array(conf["pae"])
    contact_probs = np.array(conf["contact_probs"])
    token_chain_ids = conf["token_chain_ids"]

    return {
        "structure": structure,
        "iptm": summary["iptm"],
        "ptm": summary["ptm"],
        "ranking_score": summary["ranking_score"],
        "has_clash": summary["has_clash"],
        "fraction_disordered": summary["fraction_disordered"],
        "atom_plddts": atom_plddts,
        "mean_plddt": float(atom_plddts.mean()),
        "pae": pae,
        "contact_probs": contact_probs,
        "token_chain_ids": token_chain_ids,
        "token_res_ids": conf["token_res_ids"],
        "chain_pair_iptm": np.array(summary["chain_pair_iptm"]),
        "chain_pair_pae_min": np.array(summary["chain_pair_pae_min"]),
    }


# Usage
result = parse_af3_output("kinase_atp/")

print(f"ipTM:          {result['iptm']:.3f}  ({'high' if result['iptm'] > 0.8 else 'low'})")
print(f"pTM:           {result['ptm']:.3f}")
print(f"Ranking score: {result['ranking_score']:.3f}")
print(f"Mean pLDDT:    {result['mean_plddt']:.1f}")
print(f"Has clash:     {result['has_clash']}")
```

---

## PAE Plot

```python
import matplotlib.pyplot as plt
import numpy as np
import json

with open("job_name_confidences.json") as f:
    conf = json.load(f)

pae = np.array(conf["pae"])
chain_ids = conf["token_chain_ids"]

# Find chain boundaries for dividers
boundaries = [0]
prev = chain_ids[0]
for i, c in enumerate(chain_ids[1:], 1):
    if c != prev:
        boundaries.append(i)
        prev = c
boundaries.append(len(chain_ids))

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(pae, cmap="Greens_r", vmin=0, vmax=30)
plt.colorbar(im, ax=ax, label="Predicted Aligned Error (Å)")

# Draw chain boundaries
for b in boundaries[1:-1]:
    ax.axhline(b - 0.5, color="black", linewidth=0.5)
    ax.axvline(b - 0.5, color="black", linewidth=0.5)

ax.set_xlabel("Scored residue / token")
ax.set_ylabel("Aligned residue / token")
ax.set_title("AlphaFold 3 PAE")
plt.tight_layout()
plt.savefig("pae.png", dpi=150)
```

---

## Batch Ranking Across Multiple Jobs

```python
from pathlib import Path
import json
import pandas as pd

def collect_job_metrics(base_dir: str | Path) -> pd.DataFrame:
    """Collect summary metrics from all AF3 job directories."""
    rows = []
    for job_dir in Path(base_dir).iterdir():
        if not job_dir.is_dir():
            continue
        summary_files = list(job_dir.glob("*_summary_confidences.json"))
        if not summary_files:
            continue
        with open(summary_files[0]) as f:
            s = json.load(f)
        rows.append({
            "job": job_dir.name,
            "iptm": s.get("iptm"),
            "ptm": s.get("ptm"),
            "ranking_score": s.get("ranking_score"),
            "has_clash": s.get("has_clash"),
            "fraction_disordered": s.get("fraction_disordered"),
        })

    df = pd.DataFrame(rows).sort_values("ranking_score", ascending=False)
    return df


df = collect_job_metrics("af3_output/")
print(df.to_string(index=False))

# Filter: no clashes, ipTM > 0.6
hits = df[(~df["has_clash"]) & (df["iptm"] > 0.6)]
print(f"\n{len(hits)} passing predictions")
```
