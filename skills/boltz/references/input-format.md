# Boltz-2 Input Format Reference

Boltz-2 uses **YAML** input files. A legacy FASTA format is also accepted but lacks support for constraints, affinity, and modifications — always prefer YAML.

---

## Top-Level Schema

```yaml
version: 1                  # Optional, schema version (currently 1)
sequences:                  # Required: molecular entities
  - <entity_type>:
      id: <chain_id>
      ...
constraints:                # Optional: structural guidance
  - <constraint_type>: {...}
properties:                 # Optional: prediction outputs (e.g. affinity)
  - affinity:
      binder: <chain_id>
templates:                  # Optional: custom structure templates
  - cif: ./template.cif
```

---

## Sequences

### Protein

```yaml
sequences:
  - protein:
      id: A
      sequence: MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGD
      msa: ./msas/chain_a.a3m    # Optional: path to custom MSA (a3m format)
      cyclic: false              # Optional: cyclic topology (default false)
```

| Field | Required | Description |
|---|---|---|
| `id` | Yes | Chain ID (single string or list for homomers) |
| `sequence` | Yes | Single-letter amino acid sequence (standard 20 AAs) |
| `msa` | No | Path to A3M alignment file, or `empty` to run without MSA |
| `cyclic` | No | `true` for cyclic peptides/proteins (default `false`) |

**MSA options:**
- Omit `msa` field → must use `--use_msa_server` at runtime or provide via another mechanism
- `msa: ./path/to/alignment.a3m` → use custom alignment file
- `msa: empty` → explicitly disable MSA (single-sequence mode, lower accuracy)

**Homomeric complex** (N copies of the same chain):

```yaml
sequences:
  - protein:
      id: [A, B, C]         # 3 copies
      sequence: MKTAYIAKQRQISFVK
      msa: ./msas/monomer.a3m
```

**Heterodimer** (two different proteins):

```yaml
sequences:
  - protein:
      id: A
      sequence: MKTAYIAKQRQISFVK
      msa: ./msas/chain_a.a3m
  - protein:
      id: B
      sequence: AGLIVHSPQWFYK
      msa: ./msas/chain_b.a3m
```

**Cyclic peptide:**

```yaml
sequences:
  - protein:
      id: A
      sequence: QLEDSEVEAVAKG
      cyclic: true
```

---

### RNA

```yaml
sequences:
  - rna:
      id: R
      sequence: GCGAUUCGCAGCAUGCGU
```

| Field | Required | Description |
|---|---|---|
| `id` | Yes | Chain ID |
| `sequence` | Yes | RNA sequence using `A`, `C`, `G`, `U` (uppercase) |

---

### DNA

```yaml
sequences:
  - dna:
      id: D
      sequence: GACCTCTGAGGT
```

| Field | Required | Description |
|---|---|---|
| `id` | Yes | Chain ID |
| `sequence` | Yes | DNA sequence using `A`, `C`, `G`, `T` (uppercase) |

For double-stranded DNA, provide two chains with complementary sequences (Boltz does not auto-compute reverse complement like AF3):

```yaml
sequences:
  - dna:
      id: D
      sequence: GACCTCTGAGGT
  - dna:
      id: E
      sequence: ACCTCAGAGGTC    # reverse complement of D
```

---

### Ligand (CCD code)

```yaml
sequences:
  - ligand:
      id: B
      ccd: ATP
```

| Field | Required | Description |
|---|---|---|
| `id` | Yes | Chain ID (string or list for multiple copies) |
| `ccd` | Yes* | CCD code (Chemical Component Dictionary). *Mutually exclusive with `smiles`. |

Multiple copies of the same ligand:

```yaml
sequences:
  - ligand:
      id: [B, C]
      ccd: MG
```

Common CCD codes:
| Code | Molecule |
|---|---|
| `ATP` | Adenosine triphosphate |
| `ADP` | Adenosine diphosphate |
| `MG` | Magnesium ion |
| `ZN` | Zinc ion |
| `HEM` | Heme |
| `NAD` | NAD+ |
| `FAD` | FAD |
| `SAH` | S-adenosyl-homocysteine |
| `GDP` | Guanosine diphosphate |

Search CCD codes: https://www.rcsb.org/ligand

---

### Ligand (SMILES)

```yaml
sequences:
  - ligand:
      id: B
      smiles: "N[C@@H](Cc1ccc(O)cc1)C(=O)O"
```

| Field | Required | Description |
|---|---|---|
| `id` | Yes | Chain ID |
| `smiles` | Yes* | SMILES string. *Mutually exclusive with `ccd`. |

**Affinity constraints on ligands:**
- Maximum 128 heavy atoms (hydrogens added by RDKit then removed)
- Recommended ≤ 56 heavy atoms for best affinity prediction accuracy
- Only small molecule ligands (not protein/RNA/DNA) can be affinity binders

---

## Properties

### Affinity Prediction

Add `properties` to request binding affinity alongside structure:

```yaml
sequences:
  - protein:
      id: A
      sequence: MKTAYIAKQRQISFVK
      msa: ./msas/chain_a.a3m
  - ligand:
      id: B
      smiles: "CC(=O)Nc1ccc(O)cc1"
properties:
  - affinity:
      binder: B
```

| Field | Description |
|---|---|
| `binder` | Chain ID of the ligand to predict affinity for |

**Constraints:**
- Only **one** small molecule ligand per affinity prediction
- Target must be a protein chain
- Protein can have other co-factors/ions in addition to the binder

---

## Constraints

### Pocket Constraint

Guide ligand placement to a known binding site. Contacts are specified as `[chain_id, residue_position]` pairs (1-indexed).

```yaml
constraints:
  - pocket:
      binder: B
      contacts:
        - [A, 45]
        - [A, 67]
        - [A, 89]
        - [A, 120]
      max_distance: 6.0    # Optional: Å threshold (range 4–20, default 6)
      force: true          # Optional: apply inference-time potentials
```

| Field | Required | Description |
|---|---|---|
| `binder` | Yes | Chain ID of the ligand to constrain |
| `contacts` | Yes | List of `[chain_id, residue_position]` pairs (1-indexed) |
| `max_distance` | No | Distance threshold in Å (default 6.0, range 4–20) |
| `force` | No | Apply inference-time potentials to enforce constraint (default false) |

---

### Bond Constraint

Specify an explicit covalent bond between atoms (e.g. covalent inhibitor):

```yaml
constraints:
  - bond:
      atoms:
        - [A, 145, SG]     # [chain_id, residue_index, atom_name]
        - [B, 1, C7]
      force: true
```

| Field | Description |
|---|---|
| `atoms` | Exactly two `[chain_id, residue_index, atom_name]` triples (1-indexed) |
| `force` | Apply inference-time potentials (default false) |

Common covalent bond atoms:
| Residue | Atom | Warhead target |
|---|---|---|
| Cys | `SG` | Michael acceptors, chloromethyl ketones |
| Lys | `NZ` | NHS esters, isocyanates |
| Ser | `OG` | PMSF, DFP |
| Tyr | `OH` | Boronic acids |

---

### Contact Constraint

Restrain a specific inter-molecular distance:

```yaml
constraints:
  - contact:
      entity_1: [A, 100, CA]    # [chain_id, residue_index, atom_name]
      entity_2: [B, 50, CB]
      distance: 3.5             # Threshold in Å
      force: true
```

---

## Modifications (Post-Translational)

Apply PTMs to protein residues:

```yaml
sequences:
  - protein:
      id: A
      sequence: PVLSCGEWQLHLILPELK
modifications:
  - index: 5        # 1-indexed residue position
    ccd: SEP        # Phosphoserine
  - index: 12
    ccd: ALY        # N6-acetyllysine
```

Common PTM CCD codes:
| Code | Modification |
|---|---|
| `SEP` | Phosphoserine |
| `TPO` | Phosphothreonine |
| `PTR` | Phosphotyrosine |
| `MLY` | N6-methyl-lysine |
| `ALY` | N6-acetyllysine |
| `HYP` | 4-hydroxyproline |
| `MSE` | Selenomethionine |

---

## Templates

Provide custom structural templates to guide predictions:

```yaml
sequences:
  - protein:
      id: A
      sequence: MKTAYIAKQRQISFVK
templates:
  - cif: ./templates/homolog.cif
    chain_id: A            # Optional: chain in template to use
    template_id: A         # Optional: query chain to apply it to
    threshold: 2.0         # Optional: backbone distance threshold (Å)
    force: true            # Optional: enforce template via potentials
```

---

## Full Complex Example

```yaml
version: 1
sequences:
  - protein:
      id: A
      sequence: MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRDLYDDDDKDRWGSSK
      msa: ./msas/kinase.a3m
  - protein:
      id: [B, C]
      sequence: MKTAYIAKQRQISFVK
      msa: ./msas/adaptor.a3m
  - ligand:
      id: D
      ccd: ATP
  - ligand:
      id: E
      ccd: MG
  - ligand:
      id: F
      smiles: "O=C(NC1CC1)c1ccc(NC2=NC=CC(Nc3ccc(F)cc3)=N2)cc1"
constraints:
  - pocket:
      binder: F
      contacts:
        - [A, 145]
        - [A, 166]
        - [A, 184]
      max_distance: 6.0
  - bond:
      atoms:
        - [A, 145, SG]
        - [F, 1, C14]
      force: true
properties:
  - affinity:
      binder: F
```

---

## Legacy FASTA Format

**Supported but not recommended.** Lacks constraints, affinity, and modifications.

```fasta
>A|protein|./msas/chain_a.a3m
MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGD

>B|ccd
ATP

>C|smiles
N[C@@H](Cc1ccc(O)cc1)C(=O)O

>D|dna
GACCTCTGAGGT

>E|rna
GCGAUUCGCAGC
```

Entity type tokens: `protein`, `dna`, `rna`, `ccd`, `smiles`. The third field (after second `|`) is an optional MSA path for protein entries.
