# Chai-1 API Reference

---

## Installation

```bash
pip install chai_lab==0.6.1
```

Pin the version — API is stable but may change between releases.

---

## Primary Entry Point

### `chai_lab.chai1.run_inference`

```python
from pathlib import Path
from chai_lab.chai1 import run_inference

candidates = run_inference(
    fasta_file: Path,
    *,
    output_dir: Path,
    # MSA / templates
    use_esm_embeddings: bool = True,
    use_msa_server: bool = False,
    msa_server_url: str = "https://api.colabfold.com",
    msa_directory: Path | None = None,
    constraint_path: Path | None = None,
    use_templates_server: bool = False,
    template_hits_path: Path | None = None,
    # Inference
    recycle_msa_subsample: int = 0,
    num_trunk_recycles: int = 3,
    num_diffn_timesteps: int = 200,
    num_diffn_samples: int = 5,
    num_trunk_samples: int = 1,
    seed: int | None = None,
    device: str | None = None,
    low_memory: bool = True,
    fasta_names_as_cif_chains: bool = False,
) -> StructureCandidates
```

**Returns:** `StructureCandidates` dataclass.

---

## Output Dataclasses

### `StructureCandidates`

```python
@dataclass(frozen=True)
class StructureCandidates:
    cif_paths: list[Path]                                    # mmCIF structure files
    ranking_data: list[SampleRanking]                       # per-sample scores
    msa_coverage_plot_path: Path | None                     # MSA depth plot
    pae: Float[Tensor, "candidate num_tokens num_tokens"]  # Predicted Aligned Error
    pde: Float[Tensor, "candidate num_tokens num_tokens"]  # Predicted Distance Error
    plddt: Float[Tensor, "candidate num_tokens"]           # per-residue pLDDT
```

### `SampleRanking`

```python
@dataclass
class SampleRanking:
    asym_ids: Int[Tensor, "chain"]
    aggregate_score: Float[Tensor, "1"]   # primary ranking metric (higher = better)
    ptm_scores: PTMScores
    clash_scores: ClashScores
    plddt_scores: PLDDTScores
```

### `PTMScores`

```python
@dataclass
class PTMScores:
    complex_ptm: Float[Tensor, "1"]                            # overall fold quality (0–1)
    interface_ptm: Float[Tensor, "1"]                          # best pairwise ipTM (0–1)
    per_chain_ptm: Float[Tensor, "num_chains"]                # per-chain TM
    per_chain_pair_iptm: Float[Tensor, "num_chains num_chains"]  # pairwise interface scores
```

---

## Reading Outputs

### Access confidence scores

```python
candidates = run_inference(fasta_file=Path("input.fasta"), output_dir=Path("out/"))

for i, (cif, ranking) in enumerate(zip(candidates.cif_paths, candidates.ranking_data)):
    aggregate = ranking.aggregate_score.item()
    ptm       = ranking.ptm_scores.complex_ptm.item()
    iptm      = ranking.ptm_scores.interface_ptm.item()
    print(f"Sample {i}: aggregate={aggregate:.3f}  ptm={ptm:.3f}  iptm={iptm:.3f}")
    print(f"  Structure: {cif}")
```

### Access per-residue pLDDT

```python
plddt = candidates.plddt   # tensor: (num_samples, num_tokens)
best_plddt = plddt[0]      # first (highest-ranked) sample
mean_plddt = best_plddt.mean().item()
print(f"Mean pLDDT: {mean_plddt:.1f}")
```

### Access PAE matrix

```python
pae = candidates.pae   # tensor: (num_samples, num_tokens, num_tokens)
best_pae = pae[0].numpy()  # shape (N, N) in Ångstroms

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 7))
plt.imshow(best_pae, cmap="Greens_r", vmin=0, vmax=30)
plt.colorbar(label="PAE (Å)")
plt.title("Predicted Aligned Error")
plt.savefig("pae.png", dpi=150)
```

### Load scores from NPZ

```python
import numpy as np

data = np.load("out/scores.model_idx_0.npz")
# Available keys depend on version, typically:
# plddt, pae, pde, ptm, iptm
```

---

## Input Format Details

### FASTA-like format

```fasta
>protein|name=unique_id
SEQUENCE

>ligand|name=unique_id
SMILES_STRING

>rna|name=unique_id
RNA_SEQUENCE

>dna|name=unique_id
DNA_SEQUENCE
```

Rules:
- Each entity requires a unique `name=` in the header
- All entities in one FASTA file form a single complex
- For homodimers, include the sequence twice with different names
- Use `fasta_names_as_cif_chains=True` to map entity names to mmCIF chain IDs

### Modified residues

Use parenthetical CCD codes within the sequence:

```
AAA(SEP)AAA     # phosphoserine at position 4
CCC(MSE)CCC     # selenomethionine
AAAA(TPO)AAAA   # phosphothreonine
```

### Multimer example

```fasta
>protein|name=receptor
MGHHHHHHSSGVDLGTENLYFQSMGSSHHHHHHSSGVDLGTENLYFQS...

>protein|name=antibody_heavy
EVQLVESGGGLVQPGGSLRLSCAASGFTFS...

>protein|name=antibody_light
DIQMTQSPSSLSASVGDRVTITC...

>ligand|name=cofactor
CC(=O)Nc1ccc(O)cc1
```

---

## MSA Options

### No MSA (default, fastest)

```python
candidates = run_inference(
    fasta_file=Path("input.fasta"),
    output_dir=Path("out/"),
    use_msa_server=False,
    use_esm_embeddings=True,  # ESM still provides evolutionary info
)
```

### MMseqs2 server (recommended for accuracy)

```python
candidates = run_inference(
    fasta_file=Path("input.fasta"),
    output_dir=Path("out/"),
    use_msa_server=True,
    msa_server_url="https://api.colabfold.com",
)
```

Server is a shared resource — may be slow under heavy load.

### Precomputed MSA directory

```python
# Convert existing a3m files first:
# chai-lab a3m-to-pqt input_a3m_dir/ msas/aligned.pqt

candidates = run_inference(
    fasta_file=Path("input.fasta"),
    output_dir=Path("out/"),
    msa_directory=Path("msas/"),
)
```

MSA files must be named `aligned.pqt` and placed in the directory.

---

## Templates

### Using PDB template server

```python
candidates = run_inference(
    fasta_file=Path("input.fasta"),
    output_dir=Path("out/"),
    use_templates_server=True,
)
```

### Custom templates

Set environment variable to a directory of `.cif.gz` files:

```bash
export CHAI_TEMPLATE_CIF_FOLDER=/path/to/templates/
```

Templates must be named `{identifier}.cif.gz`. Pass template hits:

```python
candidates = run_inference(
    fasta_file=Path("input.fasta"),
    output_dir=Path("out/"),
    template_hits_path=Path("template_hits.m8"),  # m8-format hit table
)
```

---

## Restraints and Covalent Bonds

Chai-1 supports user-specified structural restraints for inter-chain contacts and covalent bonds.

```python
candidates = run_inference(
    fasta_file=Path("input.fasta"),
    output_dir=Path("out/"),
    constraint_path=Path("restraints.json"),
)
```

See `examples/restraints/README.md` and `examples/covalent_bonds/README.md` in the Chai-1 repository for format specification.

---

## Advanced: Manual Context Construction

For full control (custom embeddings, non-standard entities, programmatic constraints), use `run_folding_on_context`:

```python
from chai_lab.chai1 import run_folding_on_context
from chai_lab.data.context import AllAtomFeatureContext

# Build context manually
context = AllAtomFeatureContext(...)

candidates = run_folding_on_context(
    context=context,
    output_dir=Path("out/"),
    num_trunk_recycles=3,
    num_diffn_timesteps=200,
    num_diffn_samples=5,
)
```

---

## Environment Variables

| Variable | Purpose |
|---|---|
| `CHAI_DOWNLOADS_DIR` | Override model weight download location (default: `~/.chai/`) |
| `CHAI_TEMPLATE_CIF_FOLDER` | Directory for custom structural templates |

---

## Confidence Metric Reference

### pLDDT thresholds

| pLDDT | Confidence | Interpretation |
|---|---|---|
| 90–100 | Very high | Accurate backbone and sidechains |
| 70–90 | High | Reliable backbone |
| 50–70 | Low | Backbone topology may be correct |
| <50 | Very low | Likely disordered |

### pTM / ipTM thresholds

| Score | Threshold | Meaning |
|---|---|---|
| `complex_ptm` | >0.5 | Confident global fold |
| `interface_ptm` | >0.6 | Confident interface |
| `aggregate_score` | higher = better | Primary ranking metric |

### PAE interpretation

- Low PAE (near 0 Å) between two regions → confident relative positioning
- High PAE → regions are spatially uncertain relative to each other
- For complexes: low inter-chain PAE block = confident interface prediction

---

## Batch Processing

```python
from pathlib import Path
from chai_lab.chai1 import run_inference
import pandas as pd

results = []
for fasta in Path("inputs/").glob("*.fasta"):
    output = Path("outputs") / fasta.stem
    output.mkdir(exist_ok=True)
    
    candidates = run_inference(
        fasta_file=fasta,
        output_dir=output,
        seed=42,
    )
    
    for i, (cif, ranking) in enumerate(zip(candidates.cif_paths, candidates.ranking_data)):
        results.append({
            "name": fasta.stem,
            "sample": i,
            "cif": str(cif),
            "aggregate_score": ranking.aggregate_score.item(),
            "ptm": ranking.ptm_scores.complex_ptm.item(),
            "iptm": ranking.ptm_scores.interface_ptm.item(),
            "mean_plddt": candidates.plddt[i].mean().item(),
        })

df = pd.DataFrame(results).sort_values("aggregate_score", ascending=False)
df.to_csv("batch_results.csv", index=False)
print(df.head(20))
```
