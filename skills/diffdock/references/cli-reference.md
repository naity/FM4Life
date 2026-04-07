# DiffDock CLI Reference

---

## Entry Point

All inference is run via:

```bash
cd /path/to/DiffDock
conda activate diffdock
python -m inference [OPTIONS]
```

---

## All CLI Arguments

### Input specification

```
--protein_ligand_csv <path>
    CSV file for batch docking (overrides --protein_path and --ligand_description).
    Columns: complex_name, protein_path, ligand_description, protein_sequence
    Use empty string for unused columns.

--complex_name <str>
    Name for the output subdirectory when docking a single complex.
    Default: auto-generated as "complex_0".

--protein_path <path>
    Path to protein PDB file.
    Mutually exclusive with --protein_sequence.

--protein_sequence <str>
    Amino acid sequence. DiffDock folds it with ESMFold automatically.
    Generates {complex_name}_esmfold.pdb in output directory.
    Mutually exclusive with --protein_path.

--ligand_description <str>
    SMILES string (e.g. "COc(cc1)ccc1C#N") or path to molecular file.
    Supported formats: .sdf, .mol2, .pdb, .pdbqt
```

### Inference settings

```
--config <path>
    Default: default_inference_args.yaml
    YAML config file with model paths and hyperparameters.

--samples_per_complex <int>
    Default: 10
    Number of binding poses to generate per complex.
    More samples = better exploration but slower. Typical: 10–20.

--inference_steps <int>
    Default: 20
    Denoising diffusion steps. More = slower but more refined poses.
    5 steps is fast for screening; 40 for high-quality.

--actual_steps <int>
    Default: None (uses --inference_steps)
    Override number of actual denoising iterations if different from inference_steps.

--batch_size <int>
    Default: 10
    Number of complexes processed in parallel on GPU.
    Reduce to 1–5 for large proteins or low VRAM.

--no_final_step_noise
    Default: True (flag is present by default)
    Removes noise in the final denoising step for sharper poses.
```

### Temperature / sampling

```
--temp_sampling_tr <float>
    Default: 1.17
    Temperature for translation noise sampling.

--temp_sampling_rot <float>
    Default: 2.06
    Temperature for rotation noise sampling.

--temp_sampling_tor <float>
    Default: 7.04
    Temperature for torsion angle noise sampling.

--initial_noise_std_proportion <float>
    Default: -1.0 (uses tr_sigma_max)
    Controls initial ligand randomization magnitude.
```

### Model paths

```
--model_dir <path>
    Default: ./workdir/v1.1/score_model
    Directory containing DiffDock-L score model weights.

--ckpt <str>
    Default: best_ema_inference_epoch_model.pt
    Score model checkpoint filename within --model_dir.

--confidence_model_dir <path>
    Default: ./workdir/v1.1/confidence_model
    Directory containing confidence model weights.

--confidence_ckpt <str>
    Default: best_model_epoch75.pt
    Confidence model checkpoint filename.
```

### Output

```
--out_dir <path>
    Default: results/user_inference
    Root directory for output files.
    Each complex gets a subdirectory: {out_dir}/{complex_name}/

--save_visualisation
    If set, saves reverse diffusion trajectory as PDB file.
    Generates rank{N}_reverseprocess.pdb alongside pose SDFs.

--remove_hs
    Remove hydrogen atoms from output SDF files.

--loglevel <str>
    Default: WARNING
    Logging verbosity: DEBUG, INFO, WARNING, ERROR
```

---

## Batch CSV Format

Columns (all required, use empty string for unused):

```csv
complex_name,protein_path,ligand_description,protein_sequence
1a0q,data/proteins/1a0q.pdb,data/ligands/1a0q.sdf,
1b2r,data/proteins/1b2r.pdb,CC(=O)Nc1ccc(O)cc1,
new_target,,COc1ccc(C#N)cc1,MVHLTPEEKSAVTALWGKVNV...
```

- `complex_name` — output subdirectory name; must be unique
- `protein_path` — path to PDB; leave empty if using `protein_sequence`
- `ligand_description` — SMILES string or path to SDF/mol2 file
- `protein_sequence` — amino acid sequence; leave empty if using `protein_path`

---

## Output File Structure

```
{out_dir}/
└── {complex_name}/
    ├── rank1_confidence{score}.sdf         ← best pose
    ├── rank2_confidence{score}.sdf
    ├── rank3_confidence{score}.sdf
    ├── ...
    ├── rank{N}_confidence{score}.sdf       ← N = samples_per_complex
    └── rank1_reverseprocess.pdb            ← (if --save_visualisation)
```

All SDFs contain the ligand in 3D coordinates aligned to the input protein. Open with the protein PDB in PyMOL or ChimeraX to visualize the complex.

---

## Parsing Output in Python

### Collect poses with confidence scores

```python
import os
import re
from pathlib import Path
from rdkit import Chem

def parse_diffdock_output(complex_dir: str) -> list[dict]:
    """Parse DiffDock output directory, return poses sorted by confidence."""
    poses = []
    for fname in os.listdir(complex_dir):
        if not fname.endswith(".sdf"):
            continue
        m = re.search(r"rank(\d+)_confidence(-?\d+\.?\d*)", fname)
        if not m:
            continue
        rank = int(m.group(1))
        confidence = float(m.group(2))
        path = os.path.join(complex_dir, fname)
        mol = Chem.SDMolSupplier(path, removeHs=False)[0]
        poses.append({
            "rank": rank,
            "confidence": confidence,
            "path": path,
            "mol": mol,
        })
    return sorted(poses, key=lambda x: x["confidence"], reverse=True)


poses = parse_diffdock_output("results/my_docking/complex_0")
for p in poses[:3]:
    print(f"  Rank {p['rank']}  confidence={p['confidence']:.3f}  {p['path']}")
```

### Filter by confidence threshold

```python
HIGH_CONF = 0.0
MOD_CONF  = -1.5

good_poses = [p for p in poses if p["confidence"] > MOD_CONF]
top_pose   = poses[0]  # always take rank1 regardless; inspect visually
```

### Save top pose aligned with protein

```python
from rdkit import Chem

# Top pose as SDF
top_mol = Chem.SDMolSupplier(top_pose["path"], removeHs=False)[0]
writer = Chem.SDWriter("top_pose.sdf")
writer.write(top_mol)
writer.close()
```

---

## Confidence Score Reference

The confidence model is a separate neural network trained to classify pose RMSD against the true binding mode.

| Score | Interpretation |
|---|---|
| `> 0` | High confidence — model predicts low RMSD to true pose |
| `-1.5` to `0` | Moderate — plausible pose, uncertain accuracy |
| `< -1.5` | Low — likely inaccurate; deprioritize |

**Shift thresholds downward for:**
- Apo (unbound) protein conformations
- Large or unusual ligands
- Multi-chain proteins or large complexes

**Confidence ≠ binding affinity.** Use MM-PBSA, GNINA rescoring, or FEP for affinity estimation.

---

## DiffDock-L vs Original DiffDock

| | DiffDock (v1.0) | DiffDock-L (current default) |
|---|---|---|
| Paper | ICLR 2023 | ICLR 2024 |
| arXiv | 2210.01776 | 2402.18396 |
| Training | PDBBind | BindingMOAD 2020 |
| Apo generalization | Lower | Higher (+3–5% on DockGen) |
| Inference steps | 20 | 20 |
| Model dir | `workdir/v1.0/` | `workdir/v1.1/` |

The repository defaults to DiffDock-L. To use the original:

```bash
git checkout v1.0
# Use --model_dir workdir/v1.0/score_model --confidence_model_dir workdir/v1.0/confidence_model
```

---

## Common Failure Modes

| Symptom | Likely cause | Fix |
|---|---|---|
| All confidence scores very negative | Ligand/pocket incompatibility | Check SMILES validity; try known active compound |
| `RDKit error: can't parse SMILES` | Invalid SMILES | Validate with `Chem.MolFromSmiles(smiles)` |
| CUDA OOM | batch_size too high | Reduce `--batch_size` to 1–5 |
| ESMFold OOM | Protein sequence > 4096 tokens | Use GPU with ≥16 GB VRAM |
| Slow inference | Running on CPU | Ensure CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"` |
| Poses in wrong region | Apo conformation | Expect lower confidence; try multiple runs |

---

## GPU Memory Guidelines

| Protein size | Recommended batch_size | Approx. VRAM |
|---|---|---|
| <300 residues | 10 (default) | 6–8 GB |
| 300–700 residues | 5 | 8–12 GB |
| >700 residues | 1–2 | 12+ GB |

---

## Web UI

DiffDock includes a Gradio web interface:

```bash
python app/main.py
# Opens at http://localhost:7860
```

Useful for single-complex interactive docking without writing CLI commands.
