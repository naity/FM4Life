# AlphaFold 3 Input Format Reference

Full JSON schema for AF3 local install (`alphafold3` dialect, version 1).

The web server (alphafoldserver.com) uses a simplified `alphafoldserver` dialect — entity types and field names differ slightly, and it auto-converts uploaded files.

---

## Top-Level Structure

```json
{
  "name": "job_name",
  "modelSeeds": [1, 2, 3],
  "sequences": [ ... ],
  "bondedAtomPairs": [ ... ],
  "userCCD": "...",
  "dialect": "alphafold3",
  "version": 1
}
```

| Field | Required | Description |
|---|---|---|
| `name` | Yes | Job name; used as output directory name. Lowercase, no spaces recommended. |
| `modelSeeds` | Yes | List of integer seeds. Each seed generates 5 samples → `len(modelSeeds) × 5` total predictions. |
| `sequences` | Yes | List of entity objects (protein, RNA, DNA, ligand). |
| `bondedAtomPairs` | No | Explicit covalent bonds between atoms in different chains (e.g., covalent modifications). |
| `userCCD` | No | Custom CCD (Chemical Component Dictionary) entry in mmCIF format for novel ligands. |
| `dialect` | No | `"alphafold3"` (local) or `"alphafoldserver"` (web). Defaults to `"alphafold3"`. |
| `version` | No | Schema version. Currently `1`. |

---

## Entity Types

### Protein

```json
{
  "protein": {
    "id": "A",
    "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGD",
    "modifications": [],
    "unpairedMsa": null,
    "pairedMsa": null,
    "templates": []
  }
}
```

| Field | Required | Description |
|---|---|---|
| `id` | Yes | Chain ID (string or list of strings for homomers). |
| `sequence` | Yes | Single-letter amino acid sequence. Standard 20 AAs only. |
| `modifications` | No | List of PTM objects (see below). |
| `unpairedMsa` | No | Custom unpaired MSA in A3M format (overrides database search). |
| `pairedMsa` | No | Custom paired MSA in A3M format (for multimers). |
| `templates` | No | Custom template structures (list of template objects). |

**Homomeric protein** (multiple copies of same sequence):

```json
{
  "protein": {
    "id": ["A", "B", "C"],
    "sequence": "MKTAYIAKQRQISFVK"
  }
}
```

Each chain ID in the list gets an independent copy of the sequence. The model treats them as identical chains.

### RNA

```json
{
  "rna": {
    "id": "C",
    "sequence": "GCGAUUCGCAGC",
    "modifications": [],
    "unpairedMsa": null
  }
}
```

| Field | Description |
|---|---|
| `sequence` | RNA sequence using standard IUPAC nucleotides: `A`, `C`, `G`, `U`. Uppercase. |
| `modifications` | List of modified base objects. |
| `unpairedMsa` | Custom MSA in A3M format (RNA covariance search). |

RNA does **not** support `pairedMsa` or `templates`.

### DNA

```json
{
  "dna": {
    "id": ["B", "C"],
    "sequence": "GACCTCTGAGGT"
  }
}
```

| Field | Description |
|---|---|
| `sequence` | DNA sequence using `A`, `C`, `G`, `T`. Uppercase. |
| `id` | Single chain ID or list. Providing `["B", "C"]` models a double-stranded DNA duplex (the reverse complement is computed automatically). |

For double-stranded DNA: provide the **sense strand** sequence. AF3 computes the antisense strand automatically when two chain IDs are given.

### Ligand (CCD code)

```json
{
  "ligand": {
    "id": "D",
    "ccdCodes": ["ATP"]
  }
}
```

| Field | Description |
|---|---|
| `id` | Chain ID or list (for multiple copies of the same ligand). |
| `ccdCodes` | List of Chemical Component Dictionary (CCD) codes. Most standard small molecules, cofactors, ions, and drugs have CCD codes. See [CCD](https://www.wwpdb.org/data/ccd). |

Multiple CCD codes in one ligand entry creates a **covalently bonded multi-component ligand** (e.g., a modified nucleotide). For independent ligands, use separate entries.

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
| `GDP` | Guanosine diphosphate |
| `GTP` | Guanosine triphosphate |

Search for CCD codes: https://www.rcsb.org/ligand

### Ligand (SMILES)

```json
{
  "ligand": {
    "id": "D",
    "smiles": "CC(=O)Nc1ccc(O)cc1"
  }
}
```

Use `smiles` for novel molecules not in the CCD. **Important:** SMILES `\` characters (for stereo bonds) must be escaped as `\\` in JSON.

```json
{
  "ligand": {
    "id": "D",
    "smiles": "C[C@@H](O)[C@H](N)C(=O)O"
  }
}
```

`ccdCodes` and `smiles` are mutually exclusive in one ligand entity. Use `ccdCodes` when possible (better conformer generation).

---

## Modifications

### Post-Translational Modifications (Proteins)

```json
{
  "protein": {
    "id": "A",
    "sequence": "PVLSCGEWQL",
    "modifications": [
      {"ptmType": "SEP", "ptmPosition": 3},
      {"ptmType": "TPO", "ptmPosition": 7},
      {"ptmType": "MSE", "ptmPosition": 10}
    ]
  }
}
```

`ptmPosition` is 1-indexed (residue 1 = first residue of the sequence).

Common PTM CCD codes:
| Code | Modification |
|---|---|
| `SEP` | Phosphoserine |
| `TPO` | Phosphothreonine |
| `PTR` | Phosphotyrosine |
| `MLY` | N6-methyl-lysine |
| `M3L` | N6,N6,N6-trimethyl-lysine |
| `MSE` | Selenomethionine |
| `HYP` | 4-hydroxyproline |
| `ALY` | N6-acetyllysine |

Full list: search CCD at https://www.rcsb.org/ligand with residue type filter.

### Modified Nucleotides (RNA/DNA)

```json
{
  "rna": {
    "id": "C",
    "sequence": "GCGAUUCGCAGC",
    "modifications": [
      {"modificationType": "5MC", "basePosition": 3},
      {"modificationType": "PSU", "basePosition": 8}
    ]
  }
}
```

Common modified base codes:
| Code | Modification |
|---|---|
| `5MC` | 5-methylcytidine |
| `PSU` | Pseudouridine |
| `OMG` | 2'-O-methylguanosine |
| `A2M` | 2-methyladenosine |

---

## Covalent Bonds (bondedAtomPairs)

To specify an explicit covalent bond between atoms in different chains (e.g., a covalent inhibitor bound to a cysteine):

```json
{
  "bondedAtomPairs": [
    [
      ["A", 145, "SG"],
      ["B", 1, "C7"]
    ]
  ]
}
```

Each bond is a pair of `[chain_id, residue_index, atom_name]` triples:
- `chain_id`: chain letter (matches `id` in sequences)
- `residue_index`: 1-indexed residue/atom position within the chain
- `atom_name`: PDB atom name (e.g., `SG` for cysteine sulfur, `NZ` for lysine nitrogen)

Example: covalent warhead attached to Cys145 of protein chain A, carbon C7 of ligand chain B:

```json
{
  "name": "covalent_complex",
  "modelSeeds": [1],
  "sequences": [
    {
      "protein": {
        "id": "A",
        "sequence": "MSGVAVLMHLSPNFK...VKAACSSHEQK"
      }
    },
    {
      "ligand": {
        "id": "B",
        "smiles": "CC(=O)N[C@@H](CS)C(=O)N[C@@H](Cc1ccccc1)C(=O)O"
      }
    }
  ],
  "bondedAtomPairs": [
    [["A", 145, "SG"], ["B", 1, "C7"]]
  ]
}
```

---

## Custom MSA

Override the database-generated MSA with your own alignment:

```json
{
  "protein": {
    "id": "A",
    "sequence": "MKTAYIAKQRQISFVK",
    "unpairedMsa": ">query\nMKTAYIAKQRQISFVK\n>hit1\nMKTAYIAKQRQISFVK\n>hit2\nMKAAYVAKQRQVSYVK\n",
    "pairedMsa": ""
  }
}
```

The MSA is a string in A3M format. Use `\n` for newlines (JSON string). Empty string (`""`) disables MSA (single-sequence mode — lower accuracy but faster).

For paired MSA (multimer chains), the `pairedMsa` field stores the paired alignment. Typically generated by AF3's data pipeline and written into intermediate JSON files.

---

## Templates

Provide custom structural templates (skips PDB template search):

```json
{
  "protein": {
    "id": "A",
    "sequence": "MKTAYIAKQRQISFVK",
    "templates": [
      {
        "mmcif": "...<mmCIF string>...",
        "queryIndices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        "templateIndices": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
      }
    ]
  }
}
```

| Field | Description |
|---|---|
| `mmcif` | Full mmCIF string of the template structure. |
| `queryIndices` | 0-indexed positions in the query sequence that are aligned. |
| `templateIndices` | Corresponding 0-indexed positions in the template structure. |

Both index arrays must have the same length (one-to-one correspondence).

---

## Custom CCD Entry

For novel ligands without CCD codes and without SMILES support (e.g., complex ring systems), provide a custom CCD entry in mmCIF format:

```json
{
  "name": "novel_ligand",
  "modelSeeds": [1],
  "sequences": [
    {"ligand": {"id": "B", "ccdCodes": ["LIG"]}}
  ],
  "userCCD": "data_LIG\n_chem_comp.id LIG\n_chem_comp.type 'NON-POLYMER'\n..."
}
```

The `userCCD` string must be valid CCD mmCIF format. The `ccdCodes` entry in the ligand entity references this custom code.

---

## Full Complex Example

Kinase + ATP + Mg²⁺ + inhibitor (covalent at Cys145):

```json
{
  "name": "kinase_complex",
  "modelSeeds": [1, 2, 3],
  "sequences": [
    {
      "protein": {
        "id": "A",
        "sequence": "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRDLYDDDDKDRWGSSK...",
        "modifications": [
          {"ptmType": "SEP", "ptmPosition": 32}
        ]
      }
    },
    {
      "ligand": {
        "id": "B",
        "ccdCodes": ["ATP"]
      }
    },
    {
      "ligand": {
        "id": "C",
        "ccdCodes": ["MG"]
      }
    },
    {
      "ligand": {
        "id": "D",
        "smiles": "O=C(NC1CC1)c1ccc(NC2=NC=CC(Nc3ccc(F)cc3)=N2)cc1"
      }
    }
  ],
  "bondedAtomPairs": [
    [["A", 145, "SG"], ["D", 1, "C14"]]
  ],
  "dialect": "alphafold3",
  "version": 1
}
```

---

## Web Server (alphafoldserver) Dialect

When submitting to alphafoldserver.com, the JSON format differs:

```json
{
  "name": "my_job",
  "modelSeeds": [],
  "sequences": [
    {
      "proteinChain": {
        "sequence": "MKTAYIAKQRQISFVK",
        "count": 1
      }
    },
    {
      "ligand": {
        "ligandType": "ccdCode",
        "ccdCode": "ATP"
      }
    }
  ]
}
```

Key differences:
- `"proteinChain"` instead of `"protein"`
- `"count"` for copies instead of list of IDs
- No `dialect` or `version` fields required
- `"ligandType"` field required for ligands
- Fewer entity types supported (no custom MSA, templates, or covalent bonds)

The web server auto-assigns chain IDs. Uploaded JSON files are validated and auto-converted.

---

## Generating Input with the AF3 Data Pipeline

When running the full two-stage pipeline, the data pipeline writes intermediate JSON with MSAs embedded:

```bash
# Stage 1: data pipeline (CPU, writes JSON with embedded MSAs)
docker run ... alphafold3 python run_alphafold.py \
  --json_path=/root/af_input/input.json \
  --run_data_pipeline=true \
  --run_inference=false \
  --output_dir=/root/af_output

# Stage 2: inference (GPU, reads JSON with embedded MSAs)
docker run --gpus all ... alphafold3 python run_alphafold.py \
  --json_path=/root/af_output/job_name/job_name_data.json \
  --run_data_pipeline=false \
  --run_inference=true \
  --output_dir=/root/af_output
```

The intermediate `_data.json` has `unpairedMsa` and `pairedMsa` populated automatically. This file can be reused for multiple inference runs without repeating the (slow) database search.
