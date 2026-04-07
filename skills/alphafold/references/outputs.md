# AlphaFold Output Parsing Reference

## Output File Overview

```
<target>/
├── ranked_{0..4}.pdb           ← structures sorted by mean pLDDT (0 = best)
├── relaxed_model_{1..5}.pdb    ← after Amber relaxation
├── unrelaxed_model_{1..5}.pdb  ← raw model output
├── result_model_{1..5}.pkl     ← raw numpy: pLDDT, PAE, distogram, ptm
├── ranking_debug.json          ← pLDDT per model, name→rank mapping
└── msas/                       ← MSA files (a3m, sto)
```

`ranked_0.pdb` is the file to use — it's the best model by pLDDT, Amber-relaxed if `--models_to_relax=best` (default).

---

## Reading pLDDT from a PDB File

pLDDT (0–100) is stored in the **B-factor column** of each atom record. Higher = more confident.

```python
def parse_plddt_from_pdb(pdb_path: str) -> dict:
    """
    Extract per-residue pLDDT scores from an AlphaFold PDB file.
    Returns {residue_number: plddt_score}.
    """
    plddt = {}
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            res_num = int(line[22:26].strip())
            b_factor = float(line[60:66].strip())
            # Take the first atom per residue (CA or N)
            if res_num not in plddt:
                plddt[res_num] = b_factor
    return plddt

scores = parse_plddt_from_pdb("ranked_0.pdb")
mean_plddt = sum(scores.values()) / len(scores)
print(f"Mean pLDDT: {mean_plddt:.1f}")

# High-confidence residues (pLDDT > 70)
confident = [res for res, score in scores.items() if score > 70]
print(f"Confident residues: {len(confident)}/{len(scores)}")
```

### With Biopython (recommended for full structure work)

```python
from Bio.PDB import PDBParser
import numpy as np

parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", "ranked_0.pdb")
model = structure[0]

plddt_per_residue = []
for chain in model:
    for residue in chain:
        # B-factor of CA atom = per-residue pLDDT
        if "CA" in residue:
            plddt_per_residue.append(residue["CA"].get_bfactor())

plddt = np.array(plddt_per_residue)
print(f"Mean pLDDT: {plddt.mean():.1f}")
print(f"Residues >90 pLDDT: {(plddt > 90).sum()}")
```

### pLDDT confidence thresholds

| pLDDT | Confidence | AF2 color | Interpretation |
|---|---|---|---|
| 90–100 | Very high | Dark blue | Accurate backbone + sidechain |
| 70–90 | High | Light blue | Good backbone, sidechains less reliable |
| 50–70 | Low | Yellow | Backbone topology may be correct |
| < 50 | Very low | Orange/red | Likely disordered or no reliable structure |

---

## Reading pLDDT from the Pickle Output

The `.pkl` files contain raw model outputs with more detail:

```python
import pickle
import numpy as np

with open("result_model_1.pkl", "rb") as f:
    result = pickle.load(f)

# Per-residue pLDDT (0–100)
plddt = result["plddt"]          # shape: (N_res,)
print(f"pLDDT shape: {plddt.shape}")
print(f"Mean: {plddt.mean():.1f}")

# pTM score (global confidence, 0–1) — only in pTM/multimer models
if "ptm" in result:
    print(f"pTM: {result['ptm']:.3f}")

# iptm score (interface confidence) — only in multimer models
if "iptm" in result:
    print(f"ipTM: {result['iptm']:.3f}")
```

---

## Predicted Aligned Error (PAE)

PAE is an N×N matrix where `PAE[i, j]` is the expected error (in Angstroms) in the position of residue `j` when the predicted and true structures are aligned on residue `i`. Low PAE = high confidence in the relative position.

PAE is available in two forms:

### From AFDB (JSON)

```python
import json
import numpy as np
import matplotlib.pyplot as plt

with open("P00533_pae.json") as f:
    pae_data = json.load(f)

# AFDB PAE JSON format: list with one entry containing 'predicted_aligned_error'
pae_matrix = np.array(pae_data[0]["predicted_aligned_error"])  # (N, N)

plt.figure(figsize=(8, 7))
plt.imshow(pae_matrix, cmap="Greens_r", vmin=0, vmax=30)
plt.colorbar(label="Predicted Aligned Error (Å)")
plt.xlabel("Scored residue")
plt.ylabel("Aligned residue")
plt.title("PAE Matrix")
plt.tight_layout()
plt.savefig("pae.png", dpi=150)
```

### From Local AF2 Pickle

```python
with open("result_model_1.pkl", "rb") as f:
    result = pickle.load(f)

# Only available for monomer_ptm and multimer presets
pae = result["predicted_aligned_error"]  # (N, N) in Angstroms
max_pae = result["max_predicted_aligned_error"]  # scalar, typically 31.75
```

### PAE interpretation

- **Low PAE (dark green)** in off-diagonal blocks → confident in inter-domain packing
- **High PAE** between two regions → those regions are spatially uncertain relative to each other
- **Multimer:** off-chain blocks show interface confidence (low PAE = confident interface)

---

## Distogram

The raw distogram is available in the pickle — useful for residue-residue distance analysis:

```python
logits = result["distogram"]["logits"]       # (N, N, N_bins)
bin_edges = result["distogram"]["bin_edges"] # (N_bins,) in Angstroms

# Convert to distance probability matrix
import scipy.special
probs = scipy.special.softmax(logits, axis=-1)  # (N, N, N_bins)

# Expected distance between residue pairs
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
expected_distances = (probs[:, :, :-1] * bin_centers).sum(axis=-1)  # (N, N)
```

---

## Reading ranking_debug.json

```python
import json

with open("ranking_debug.json") as f:
    ranking = json.load(f)

# ranking["order"]: list of model names from best to worst
# ranking["plddts"]: dict of model_name -> mean pLDDT
for i, name in enumerate(ranking["order"]):
    plddt = ranking["plddts"][name]
    print(f"Rank {i}: {name}  pLDDT={plddt:.1f}")
```

---

## Visualizing with py3Dmol (Jupyter)

```python
import py3Dmol

with open("ranked_0.pdb") as f:
    pdb_str = f.read()

view = py3Dmol.view(width=800, height=600)
view.addModel(pdb_str, "pdb")

# Color by pLDDT (stored in B-factor)
view.setStyle({}, {"cartoon": {"colorscheme": {"prop": "b", "gradient": "roygb", "min": 50, "max": 90}}})
view.zoomTo()
view.show()
```

---

## Batch pLDDT Summary Across Many Structures

```python
from pathlib import Path
import numpy as np
import pandas as pd

def mean_plddt(pdb_path):
    scores = []
    with open(pdb_path) as f:
        seen = set()
        for line in f:
            if not line.startswith("ATOM"):
                continue
            res_num = int(line[22:26].strip())
            if res_num not in seen:
                seen.add(res_num)
                scores.append(float(line[60:66].strip()))
    return np.mean(scores) if scores else None

rows = []
for pdb in Path("structures/").glob("*.pdb"):
    rows.append({"uniprot_id": pdb.stem, "mean_plddt": mean_plddt(pdb)})

df = pd.DataFrame(rows).sort_values("mean_plddt", ascending=False)
print(df)
```
