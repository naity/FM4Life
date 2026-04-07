# RFdiffusion Design Modes Reference

---

## Configuration System

RFdiffusion uses **Hydra** for configuration. Parameters are passed as CLI overrides:

```bash
./scripts/run_inference.py 'contigmap.contigs=[100-200]' inference.num_designs=10
```

Base config: `config/inference/base.yaml`. Symmetry config: `config/inference/symmetry.yaml` (use `--config-name=symmetry`).

---

## Contig Syntax — Full Reference

The contig string is the core of RFdiffusion's input specification.

### Syntax rules

| Pattern | Meaning | Example |
|---|---|---|
| `N-M` | Design N to M new residues | `100-200` |
| `N-N` | Design exactly N residues | `150-150` |
| `ChainStart-End` | Keep these residues from input PDB | `A10-25` |
| `Chain#` | Keep single residue | `A1083` |
| `/` | Segment separator (same chain) | `10-40/A10-25/30-40` |
| `/0` | Chain break (new chain) | `A1-100/0 70-100` |

### Detailed examples

```bash
# Unconditional monomer: exactly 150 residues
'contigmap.contigs=[150-150]'

# Unconditional: random length 100–200
'contigmap.contigs=[100-200]'

# Motif scaffolding: N-term design (10-40aa) + fixed motif A163-181 + C-term design (10-40aa)
'contigmap.contigs=[10-40/A163-181/10-40]'

# Binder design: keep target B1-100, chain break, design binder 70-100aa
'contigmap.contigs=[B1-100/0 70-100]'

# Multi-segment motif: two fixed motif regions from chain A
'contigmap.contigs=[10-20/A10-25/5-10/A50-60/10-20]'

# Keep entire chain A, design chain B
'contigmap.contigs=[A1-200/0 50-80]'

# Symmetric: C6 symmetry (80aa × 6 subunits = 480 total)
'contigmap.contigs=[480-480]'

# Symmetric motif scaffolding: 4 copies of motif for C4
'contigmap.contigs=[50/A2-4/50/0 50/A7-9/50/0 50/A12-14/50/0 50/A17-19/50/0]'

# Active site: three catalytic residues separated by design regions
'contigmap.contigs=[10-100/A1083/10-100/A1051/10-100/A1180/10-100]'
```

**Constraint for partial diffusion:** the total designed + fixed residues must exactly equal the input PDB length.

---

## Design Mode Details

### A. Unconditional Monomer

```bash
./scripts/run_inference.py \
  'contigmap.contigs=[100-200]' \
  inference.output_prefix=outputs/monomer \
  inference.num_designs=10
```

No input PDB needed. Generates random protein folds.

**With contact potential** (promotes compact structures):
```bash
./scripts/run_inference.py \
  'contigmap.contigs=[100-200]' \
  'potentials.guiding_potentials=["type:monomer_contacts,weight:0.05"]' \
  inference.output_prefix=outputs/compact_monomer \
  inference.num_designs=10
```

### B. Motif Scaffolding

Embed a functional motif from a known structure into a new protein scaffold:

```bash
./scripts/run_inference.py \
  'contigmap.contigs=[10-40/A163-181/10-40]' \
  inference.input_pdb=input_pdbs/5TPN.pdb \
  inference.output_prefix=outputs/scaffold \
  inference.num_designs=10
```

**With sequence inpainting** (redesign some motif residues):
```bash
./scripts/run_inference.py \
  'contigmap.contigs=[10-40/A163-181/10-40]' \
  'contigmap.inpaint_seq=[A163-168/A170-171/A179]' \
  inference.input_pdb=input_pdbs/5TPN.pdb \
  inference.ckpt_override_path=models/InpaintSeq_ckpt.pt \
  inference.num_designs=10
```

### C. Binder Design (PPI)

```bash
./scripts/run_inference.py \
  'contigmap.contigs=[A1-150/0 70-100]' \
  inference.input_pdb=target.pdb \
  'ppi.hotspot_res=[A59,A83,A91]' \
  inference.output_prefix=outputs/binder \
  inference.num_designs=1000 \
  inference.ckpt_override_path=models/Complex_base_ckpt.pt \
  denoiser.noise_scale_ca=0 \
  denoiser.noise_scale_frame=0
```

**Binder design protocol:**
1. Truncate target to ~200 residues around interface of interest
2. Pick 3–6 hotspot residues on the target surface
3. Generate 1,000–10,000 RFdiffusion backbones
4. Design sequences with ProteinMPNN (8 sequences per backbone)
5. Predict structures with AF2 (ColabFold)
6. Filter: keep designs where `pAE_interaction < 10` and RMSD to design < 2Å
7. Expected hit rate: ~1–5% of designs pass AF2 filter

**Zero-noise inference** (`noise_scale_ca=0, noise_scale_frame=0`) improves binder quality.

### D. Partial Diffusion

Add controlled noise to an existing structure and denoise — generates structural variants that maintain the overall fold:

```bash
./scripts/run_inference.py \
  'contigmap.contigs=[79-79]' \
  inference.input_pdb=input_pdbs/2KL8.pdb \
  diffuser.partial_T=10 \
  inference.output_prefix=outputs/variants \
  inference.num_designs=10
```

- `partial_T=10` adds ~5% noise (10/200 of full trajectory)
- `partial_T=50` adds ~25% noise (more variation)
- Contig length **must** exactly match input PDB residue count

### E. Symmetric Oligomers

Use `--config-name=symmetry` to enable symmetry mode.

**Cyclic (Cn):**
```bash
./scripts/run_inference.py --config-name=symmetry \
  inference.symmetry="C6" \
  'contigmap.contigs=[480-480]' \
  'potentials.guiding_potentials=["type:olig_contacts,weight_intra:1,weight_inter:0.1"]' \
  potentials.olig_intra_all=True \
  potentials.olig_inter_all=True \
  potentials.guide_scale=2.0 \
  potentials.guide_decay="quadratic" \
  inference.num_designs=10
```

Total residues = subunit_size × symmetry_order (e.g., 80 × 6 = 480).

**Dihedral (Dn):**
```bash
./scripts/run_inference.py --config-name=symmetry \
  inference.symmetry="D2" \
  'contigmap.contigs=[320-320]' \
  'potentials.guiding_potentials=["type:olig_contacts,weight_intra:1,weight_inter:0.1"]' \
  potentials.guide_scale=2.0 \
  potentials.guide_decay="quadratic" \
  inference.num_designs=10
```

**Tetrahedral:**
```bash
./scripts/run_inference.py --config-name=symmetry \
  inference.symmetry="tetrahedral" \
  'contigmap.contigs=[600-600]' \
  'potentials.guiding_potentials=["type:olig_contacts,weight_intra:1,weight_inter:0.1"]' \
  potentials.olig_intra_all=True \
  potentials.olig_inter_all=True \
  potentials.guide_scale=2.0 \
  potentials.guide_decay="quadratic" \
  inference.num_designs=10
```

### F. Active Site Scaffolding

Design enzyme scaffolds around catalytic residues:

```bash
./scripts/run_inference.py \
  'contigmap.contigs=[10-100/A1083/10-100/A1051/10-100/A1180/10-100]' \
  inference.input_pdb=input_pdbs/5an7.pdb \
  'potentials.guiding_potentials=["substrate_contacts:s=1,r_0=8,rep_r_0=5.0,rep_s=2,rep_r_min=1"]' \
  potentials.substrate=LLK \
  potentials.guide_scale=1 \
  inference.ckpt_override_path=models/ActiveSite_ckpt.pt \
  inference.num_designs=10
```

Use `Base_epoch8_ckpt.pt` for metal-binding designs.

### G. Cyclic Peptides

**Macrocyclic monomer:**
```bash
./scripts/run_inference.py \
  'contigmap.contigs=[12-18]' \
  inference.cyclic=True \
  inference.cyc_chains=a \
  inference.output_prefix=outputs/cyclic_peptide \
  inference.num_designs=10
```

**Macrocyclic binder:**
```bash
./scripts/run_inference.py \
  'contigmap.contigs=[12-18/A3-117/0]' \
  'ppi.hotspot_res=[A51,A52,A50,A48,A62,A65]' \
  inference.input_pdb=target.pdb \
  inference.cyclic=True \
  inference.cyc_chains=a \
  diffuser.T=50 \
  inference.num_designs=10
```

### H. Flexible Peptide Binding

Design a binder where the peptide target is flexible:

```bash
./scripts/run_inference.py \
  'contigmap.contigs=[70-100/0 B165-178]' \
  'contigmap.inpaint_str=[B165-178]' \
  'contigmap.inpaint_str_strand=[B165-178]' \
  inference.input_pdb=peptide_target.pdb \
  inference.num_designs=10
```

---

## Guiding Potentials

Potentials bias the diffusion process toward desired structural properties:

```bash
# Compact monomers
'potentials.guiding_potentials=["type:monomer_contacts,weight:0.05"]'

# Oligomerization contacts
'potentials.guiding_potentials=["type:olig_contacts,weight_intra:1,weight_inter:0.1"]'

# Substrate proximity for active sites
'potentials.guiding_potentials=["substrate_contacts:s=1,r_0=8,rep_r_0=5.0,rep_s=2,rep_r_min=1"]'
```

Always pair with `potentials.guide_scale` and optionally `potentials.guide_decay="quadratic"`.

---

## Fold Conditioning

Generate secondary structure and block adjacency constraints from a reference PDB:

```bash
python helper_scripts/make_secstruc_adj.py \
  --input_pdb reference.pdb \
  --out_dir ./fold_conditioning/
```

Outputs `{name}_ss.pt` and `{name}_adj.pt`, used with `Complex_Fold_base_ckpt.pt` or `InpaintSeq_Fold_ckpt.pt`.

---

## Diffusion Timesteps

| `diffuser.T` | Speed | Quality | Use when |
|---|---|---|---|
| 20 | ~10× faster | Good | Rapid screening |
| 50 | Default | Good | General purpose |
| 200 | Full | Best | Final production designs |

For partial diffusion, `diffuser.partial_T` controls how much noise is added (lower = closer to input).

---

## Output Files

Each design produces:
- `{prefix}_{n}.pdb` — backbone-only PDB (Cα, N, C, O)
- `{prefix}_{n}.trb` — pickle with metadata, contig mapping, and internal scores

The PDBs have **no sequence** — all residues are glycine/alanine placeholders. Use ProteinMPNN to assign sequences.

---

## Example Shell Scripts

The `examples/` directory contains ready-to-run scripts:

| Script | Design mode |
|---|---|
| `design_unconditional.sh` | Basic monomer |
| `design_motifscaffolding.sh` | Motif scaffolding |
| `design_ppi.sh` | Binder design |
| `design_partialdiffusion.sh` | Partial diffusion |
| `design_enzyme.sh` | Active site scaffolding |
| `design_cyclic_oligos.sh` | C6 symmetric oligomers |
| `design_dihedral_oligos.sh` | D2 symmetric oligomers |
| `design_tetrahedral_oligos.sh` | Tetrahedral symmetry |
| `design_macrocyclic_monomer.sh` | Cyclic peptide |
| `design_macrocyclic_binder.sh` | Cyclic peptide binder |
| `design_nickel.sh` | Metal-binding (C4) |
