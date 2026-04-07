# Boltz-2 Output Parsing Reference

---

## Output Directory Structure

```
<out_dir>/predictions/<job_name>/
├── <job_name>_model_0.cif              ← predicted structure (mmCIF)
├── <job_name>_model_0.pdb              ← (if --output_format pdb)
├── confidence_<job_name>_model_0.json  ← confidence metrics
├── affinity_<job_name>.json            ← affinity predictions (if requested)
├── pae_<job_name>_model_0.npz          ← PAE matrix
├── pde_<job_name>_model_0.npz          ← Predicted Distance Error
└── plddt_<job_name>_model_0.npz        ← per-residue pLDDT
```

With `--diffusion_samples 5`: files for `_model_0` through `_model_4`. Each sample has its own confidence JSON; affinity is aggregated across samples into one file.

---

## Reading the Structure (mmCIF)

### With gemmi (recommended)

```python
import gemmi
import numpy as np

structure = gemmi.read_structure("predictions/my_job/my_job_model_0.cif")
model = structure[0]

# Iterate chains, residues, atoms
for chain in model:
    for residue in chain:
        for atom in residue:
            print(f"{chain.name} {residue.name}{residue.seqid} {atom.name}: "
                  f"({atom.pos.x:.2f}, {atom.pos.y:.2f}, {atom.pos.z:.2f})")

# Extract Cα coordinates (protein only)
ca_coords = []
for chain in model:
    for residue in chain:
        ca = residue.find_atom("CA", "\0")
        if ca:
            ca_coords.append([ca.pos.x, ca.pos.y, ca.pos.z])
ca_coords = np.array(ca_coords)   # shape: (n_residues, 3)
```

### With Biopython

```python
from Bio.PDB import MMCIFParser
import numpy as np

parser = MMCIFParser(QUIET=True)
structure = parser.get_structure("boltz", "my_job_model_0.cif")
model = structure[0]

for chain in model:
    for residue in chain:
        if "CA" in residue:
            coords = residue["CA"].get_vector().get_array()
            b_factor = residue["CA"].get_bfactor()  # pLDDT stored here
            print(f"Chain {chain.id} res {residue.id[1]}: pLDDT={b_factor:.1f}")
```

### Convert to PDB

```python
import gemmi

structure = gemmi.read_structure("my_job_model_0.cif")
structure.write_pdb("my_job_model_0.pdb")
```

---

## Confidence JSON

```python
import json
import numpy as np

with open("predictions/my_job/confidence_my_job_model_0.json") as f:
    conf = json.load(f)

print(conf.keys())
# dict_keys(['confidence_score', 'ptm', 'iptm', 'complex_plddt',
#            'complex_iplddt', 'complex_pde', 'complex_ipde',
#            'plddt', 'chains_ptm', 'pair_chains_iptm'])
```

### Scalar metrics

```python
score   = conf["confidence_score"]   # 0–1, primary ranking metric
iptm    = conf["iptm"]               # 0–1, interface confidence
ptm     = conf["ptm"]                # 0–1, global fold confidence
cplddt  = conf["complex_plddt"]      # 0–100, mean pLDDT over complex
ciplddt = conf["complex_iplddt"]     # 0–100, pLDDT at interface
cpde    = conf["complex_pde"]        # Å, mean predicted distance error
cipde   = conf["complex_ipde"]       # Å, PDE at interface

print(f"confidence_score : {score:.3f}")
print(f"ipTM             : {iptm:.3f}  ({'high' if iptm > 0.8 else 'medium' if iptm > 0.6 else 'low'})")
print(f"pTM              : {ptm:.3f}")
print(f"complex_pLDDT    : {cplddt:.1f}")
```

**confidence_score formula:** `0.8 × (complex_plddt / 100) + 0.2 × iptm`

**ipTM thresholds:**
| ipTM | Interpretation |
|---|---|
| > 0.8 | High confidence |
| 0.6–0.8 | Medium (gray zone) |
| < 0.6 | Low confidence |

### Per-chain pLDDT

```python
# plddt: dict mapping chain_id → per-residue pLDDT list
plddt_by_chain = conf["plddt"]       # {"A": [82.1, 91.3, ...], "B": [...]}

for chain_id, plddts in plddt_by_chain.items():
    arr = np.array(plddts)
    print(f"Chain {chain_id}: mean={arr.mean():.1f}, min={arr.min():.1f}, max={arr.max():.1f}")
```

**pLDDT thresholds:**
| pLDDT | Confidence |
|---|---|
| 90–100 | Very high |
| 70–90 | High |
| 50–70 | Low |
| < 50 | Very low (likely disordered) |

### Per-chain-pair ipTM

```python
# pair_chains_iptm: dict of "ChainA_ChainB" → ipTM value
pair_iptm = conf["pair_chains_iptm"]   # {"A_B": 0.84, "A_C": 0.71, ...}

for pair, val in pair_iptm.items():
    print(f"  {pair}: ipTM = {val:.3f}")
```

---

## Affinity JSON

```python
import json

with open("predictions/my_job/affinity_my_job.json") as f:
    aff = json.load(f)

print(aff)
# {
#   "affinity_probability_binary": 0.85,
#   "affinity_pred_value": -2.1
# }

prob  = aff["affinity_probability_binary"]  # 0–1, hit discovery
logIC = aff["affinity_pred_value"]           # log10(IC50 in μM)

# Convert to human-readable IC50
ic50_uM = 10 ** logIC
ic50_nM = ic50_uM * 1000

# Convert to ΔG (kcal/mol)
dG = (6 - logIC) * 1.364

print(f"Binder probability : {prob:.2f}  ({'binder' if prob > 0.5 else 'non-binder'})")
print(f"Affinity pred      : {logIC:.2f}  (log10 IC50 μM)")
print(f"IC50               : {ic50_nM:.1f} nM")
print(f"ΔG                 : {dG:.2f} kcal/mol")
```

**When to use which metric:**

| Use case | Metric | Rationale |
|---|---|---|
| Screening a library (binders vs. decoys) | `affinity_probability_binary` | Trained for binary classification |
| Ranking active compounds by potency | `affinity_pred_value` | Trained for quantitative ranking |
| Comparing active vs. inactive | ⚠️ Neither reliably | Use binary for this |

---

## PAE, PDE, and pLDDT Arrays

The `.npz` files contain arrays indexed by residue/token, in chain order matching the YAML `sequences`.

```python
import numpy as np

pae_data   = np.load("predictions/my_job/pae_my_job_model_0.npz")
pde_data   = np.load("predictions/my_job/pde_my_job_model_0.npz")
plddt_data = np.load("predictions/my_job/plddt_my_job_model_0.npz")

pae   = pae_data["pae"]       # shape: (N_tokens, N_tokens), in Å
pde   = pde_data["pde"]       # shape: (N_tokens, N_tokens), in Å
plddt = plddt_data["plddt"]   # shape: (N_tokens,), 0–100

print(f"PAE shape  : {pae.shape}")
print(f"pLDDT mean : {plddt.mean():.1f}")
```

### Inter-chain PAE

```python
# Build token-to-chain index from confidence JSON
chain_lengths = {k: len(v) for k, v in conf["plddt"].items()}

# Build index slices
slices = {}
offset = 0
for chain_id, length in chain_lengths.items():
    slices[chain_id] = slice(offset, offset + length)
    offset += length

# PAE between chain A and chain B
pae_AB = pae[slices["A"], slices["B"]]
print(f"Mean inter-chain PAE (A→B): {pae_AB.mean():.2f} Å")
```

---

## PAE Plot

```python
import matplotlib.pyplot as plt
import numpy as np
import json

pae = np.load("predictions/my_job/pae_my_job_model_0.npz")["pae"]

with open("predictions/my_job/confidence_my_job_model_0.json") as f:
    conf = json.load(f)

# Chain boundaries
chain_lengths = {k: len(v) for k, v in conf["plddt"].items()}
boundaries = [0]
for length in chain_lengths.values():
    boundaries.append(boundaries[-1] + length)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(pae, cmap="Greens_r", vmin=0, vmax=30)
plt.colorbar(im, ax=ax, label="Predicted Aligned Error (Å)")

for b in boundaries[1:-1]:
    ax.axhline(b - 0.5, color="black", linewidth=0.8)
    ax.axvline(b - 0.5, color="black", linewidth=0.8)

labels = list(chain_lengths.keys())
ticks = [(boundaries[i] + boundaries[i+1]) // 2 for i in range(len(labels))]
ax.set_xticks(ticks); ax.set_xticklabels(labels)
ax.set_yticks(ticks); ax.set_yticklabels(labels)
ax.set_title("Boltz-2 PAE")
plt.tight_layout()
plt.savefig("pae.png", dpi=150)
```

---

## Ranking Multiple Samples

```python
from pathlib import Path
import json, numpy as np

def rank_samples(pred_dir: str | Path) -> list[dict]:
    """Rank all model samples in a prediction directory by confidence_score."""
    pred_dir = Path(pred_dir)
    rows = []
    for conf_file in sorted(pred_dir.glob("confidence_*_model_*.json")):
        with open(conf_file) as f:
            conf = json.load(f)
        sample = conf_file.stem.split("_model_")[-1]
        rows.append({
            "sample": int(sample),
            "confidence_score": conf["confidence_score"],
            "iptm": conf["iptm"],
            "ptm": conf["ptm"],
            "complex_plddt": conf["complex_plddt"],
        })
    rows.sort(key=lambda x: x["confidence_score"], reverse=True)
    return rows

ranking = rank_samples("predictions/my_job/")
for r in ranking:
    print(f"model_{r['sample']}: score={r['confidence_score']:.3f}  "
          f"ipTM={r['iptm']:.3f}  pLDDT={r['complex_plddt']:.1f}")
```

---

## Batch Collection Across Jobs

```python
from pathlib import Path
import json
import pandas as pd

def collect_boltz_metrics(base_dir: str | Path) -> pd.DataFrame:
    """Collect best-sample metrics from all Boltz-2 job directories."""
    rows = []
    for job_dir in sorted(Path(base_dir).iterdir()):
        if not job_dir.is_dir():
            continue
        conf_files = sorted(job_dir.glob("confidence_*_model_*.json"))
        if not conf_files:
            continue

        # Pick best sample by confidence_score
        best = None
        for cf in conf_files:
            with open(cf) as f:
                c = json.load(f)
            if best is None or c["confidence_score"] > best["confidence_score"]:
                best = c
                best["_file"] = cf.name

        # Affinity (optional)
        aff_files = list(job_dir.glob("affinity_*.json"))
        aff = {}
        if aff_files:
            with open(aff_files[0]) as f:
                aff = json.load(f)

        rows.append({
            "job": job_dir.name,
            "confidence_score": best["confidence_score"],
            "iptm": best["iptm"],
            "ptm": best["ptm"],
            "complex_plddt": best["complex_plddt"],
            "affinity_binary": aff.get("affinity_probability_binary"),
            "affinity_log_ic50": aff.get("affinity_pred_value"),
        })

    df = pd.DataFrame(rows).sort_values("confidence_score", ascending=False)
    return df


df = collect_boltz_metrics("predictions/")
print(df.to_string(index=False))

# Filter: good structural confidence + predicted binder
hits = df[(df["iptm"] > 0.6) & (df["affinity_binary"] > 0.5)]
print(f"\n{len(hits)} structural hits with affinity_binary > 0.5")

# Rank by affinity among hits
hits_ranked = hits.sort_values("affinity_log_ic50")
print(hits_ranked[["job", "iptm", "affinity_binary", "affinity_log_ic50"]])
```

---

## Complete Parsing Example

```python
"""Parse a single Boltz-2 output directory."""
import json
from pathlib import Path
import numpy as np
import gemmi


def parse_boltz_output(pred_dir: str | Path, sample: int = 0) -> dict:
    """
    Parse a Boltz-2 prediction directory.

    Args:
        pred_dir: Path to predictions/<job_name>/ directory
        sample: Which model sample to load (default 0)

    Returns:
        Dict with structure, all confidence metrics, and optional affinity
    """
    pred_dir = Path(pred_dir)
    job_name = pred_dir.name

    cif_path  = pred_dir / f"{job_name}_model_{sample}.cif"
    conf_path = pred_dir / f"confidence_{job_name}_model_{sample}.json"
    pae_path  = pred_dir / f"pae_{job_name}_model_{sample}.npz"
    aff_path  = pred_dir / f"affinity_{job_name}.json"

    structure = gemmi.read_structure(str(cif_path))

    with open(conf_path) as f:
        conf = json.load(f)

    pae = np.load(pae_path)["pae"]

    result = {
        "structure": structure,
        "confidence_score": conf["confidence_score"],
        "iptm": conf["iptm"],
        "ptm": conf["ptm"],
        "complex_plddt": conf["complex_plddt"],
        "complex_iplddt": conf["complex_iplddt"],
        "complex_pde": conf["complex_pde"],
        "plddt_by_chain": conf["plddt"],
        "pair_chains_iptm": conf.get("pair_chains_iptm", {}),
        "pae": pae,
    }

    if aff_path.exists():
        with open(aff_path) as f:
            aff = json.load(f)
        result["affinity_binary"] = aff["affinity_probability_binary"]
        result["affinity_log_ic50"] = aff["affinity_pred_value"]
        result["affinity_ic50_nM"] = 10 ** aff["affinity_pred_value"] * 1000
        result["affinity_dG_kcal"] = (6 - aff["affinity_pred_value"]) * 1.364

    return result


# Example
result = parse_boltz_output("predictions/kinase_inhibitor/")

print(f"Confidence : {result['confidence_score']:.3f}")
print(f"ipTM       : {result['iptm']:.3f}")
print(f"pLDDT      : {result['complex_plddt']:.1f}")
if "affinity_ic50_nM" in result:
    print(f"Binder prob: {result['affinity_binary']:.2f}")
    print(f"IC50       : {result['affinity_ic50_nM']:.1f} nM")
    print(f"ΔG         : {result['affinity_dG_kcal']:.2f} kcal/mol")
```
