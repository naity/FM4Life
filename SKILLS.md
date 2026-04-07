---
name: fm4life
description: Master index for FM4Life — a collection of skills for life science foundation models. Load this skill when a user asks about any life science AI model, protein analysis, structure prediction, protein design, molecular docking, genomics, RNA analysis, or single-cell biology. This index helps you choose the right specialized skill to load for the user's task.
---

# FM4Life — Skill Index

This file lists all available skills for life science foundation models. Use it to identify which skill(s) to load for the user's task, then read the full `SKILL.md` in the matching skill directory for detailed instructions.

## Task routing

| Task | Load skill |
|---|---|
| Embed protein sequences for ML | `esm2` · `esmc` · `prott5` |
| Generate or design protein sequences | `esm3` · `proteinmpnn` |
| Predict protein structure | `alphafold` · `alphafold3` · `boltz` · `chai1` |
| Predict protein-ligand complex structure | `alphafold3` · `boltz` · `chai1` |
| Predict binding affinity | `boltz` |
| Dock a small molecule to a protein | `diffdock` |
| Score protein mutations (zero-shot) | `esm2` · `esm3` |
| Score DNA variants | `evo2` |
| Design a new protein backbone | `rfdiffusion` |
| Design sequences for a backbone | `proteinmpnn` |
| Design a protein binder end-to-end | `rfdiffusion` → `proteinmpnn` → `alphafold` |
| Translate between sequence and structure tokens | `prostt5` |
| Embed RNA sequences | `rnafm` |
| Predict RNA secondary structure | `rnafm` |
| Analyze scRNA-seq / annotate cells | `scgpt` |
| Predict perturbation responses | `scgpt` |
| Generate DNA sequences | `evo2` |

## Available skills

### esm2 — Protein Embeddings & Variant Scoring
- **Path:** `skills/esm2/SKILL.md`
- **Domain:** Protein Language Models
- **Triggers:** protein embeddings, ESM-2, variant scoring, zero-shot fitness, ESMFold, protein representations for ML
- **Summary:** Encoder-only model (Meta FAIR) trained on 250M+ UniRef50 sequences. Per-residue and per-sequence embeddings, zero-shot variant effect scoring, contact prediction, quick structure prediction via ESMFold.

### esm3 — Generative Protein Design
- **Path:** `skills/esm3/SKILL.md`
- **Domain:** Protein Language Models
- **Triggers:** ESM3, generative protein design, multimodal protein modeling, Forge API, sequence/structure co-generation, masked protein completion
- **Summary:** Generative multimodal model (EvolutionaryScale) over sequence + structure + function tracks. Designs novel proteins, completes masked sequences, inverse folding, function-conditioned generation, chain-of-thought iterative refinement.

### esmc — Fast Protein Embeddings
- **Path:** `skills/esmc/SKILL.md`
- **Domain:** Protein Language Models
- **Triggers:** ESM-C, ESM Cambrian, fast protein embeddings, esmc-300m, esmc-600m, esmc-6b
- **Summary:** ~3x faster than ESM2 with better embedding quality. Prefer over ESM2 when embeddings are the main goal. Available in 300M / 600M / 6B sizes.

### prott5 — Protein Embeddings (T5 Architecture)
- **Path:** `skills/prott5/SKILL.md`
- **Domain:** Protein Language Models
- **Triggers:** ProtT5, ProtTrans, ProtBERT, Rostlab, HuggingFace protein language models
- **Summary:** Protein embeddings from T5 encoder-decoder architecture (Rostlab). Competitive with ESM2. Runs via HuggingFace Transformers — good option when you want to stay in the HF ecosystem.

### prostt5 — Sequence-Structure Translation
- **Path:** `skills/prostt5/SKILL.md`
- **Domain:** Protein Language Models
- **Triggers:** ProstT5, 3Di tokens, Foldseek, structural alphabet, sequence-structure translation
- **Summary:** Translates between amino acid sequences and 3Di structural alphabet tokens (Foldseek-compatible). Unique: uses discrete structure tokens rather than 3D coordinates. Also provides structure-aware embeddings.

### alphafold — Protein Structure Prediction
- **Path:** `skills/alphafold/SKILL.md`
- **Domain:** Structure Prediction
- **Triggers:** AlphaFold, AF2, AFDB, ColabFold, pLDDT, PAE, protein folding, structure from sequence
- **Summary:** Gold-standard single-chain and multimer structure prediction (DeepMind). Also covers AFDB lookup for known structures and ColabFold for fast MSA-based prediction without local MSA databases.

### alphafold3 — Biomolecular Complex Prediction
- **Path:** `skills/alphafold3/SKILL.md`
- **Domain:** Structure Prediction
- **Triggers:** AlphaFold 3, AF3, protein-ligand structure, protein-DNA, protein-RNA, PTMs, drug-target modeling
- **Summary:** Predicts structures of mixed biomolecular complexes — protein + ligand + DNA + RNA + ions + PTMs. Handles systems AF2 cannot model. Non-commercial license (CC-BY-NC-SA 4.0).

### boltz — Structure + Binding Affinity Prediction
- **Path:** `skills/boltz/SKILL.md`
- **Domain:** Structure Prediction
- **Triggers:** Boltz, Boltz-2, binding affinity, IC50, delta-G, compound screening, hit discovery, pocket constraints
- **Summary:** Structure prediction with integrated binding affinity estimation (MIT license). Supports proteins, ligands, DNA, RNA, cyclic peptides, and user-specified pocket constraints.

### chai1 — Biomolecular Structure (Commercial-Friendly)
- **Path:** `skills/chai1/SKILL.md`
- **Domain:** Structure Prediction
- **Triggers:** Chai-1, chai-lab, biomolecular structure, AlphaFold alternative, commercial structure prediction
- **Summary:** Biomolecular structure prediction for proteins, ligands, RNA, and DNA. Apache 2.0 licensed — commercial use allowed. Python API via `chai_lab` package.

### rfdiffusion — De Novo Backbone Generation
- **Path:** `skills/rfdiffusion/SKILL.md`
- **Domain:** Protein Design
- **Triggers:** RFdiffusion, backbone design, motif scaffolding, binder design, de novo protein, symmetric oligomers, protein diffusion
- **Summary:** Generates protein backbones via denoising diffusion (Baker Lab). Unconditional generation, motif scaffolding, binder design, symmetric oligomers, partial diffusion for local redesign. Pairs with ProteinMPNN for sequence design.

### proteinmpnn — Inverse Folding / Sequence Design
- **Path:** `skills/proteinmpnn/SKILL.md`
- **Domain:** Protein Design
- **Triggers:** ProteinMPNN, inverse folding, sequence design, Baker Lab sequence design, fixed residues, tied positions
- **Summary:** Designs amino acid sequences for a given protein backbone structure (Baker Lab). Supports fixed positions, symmetric oligomers with tied sequences, PSSM guidance, sequence scoring, and amino acid bias.

### diffdock — Protein-Ligand Docking
- **Path:** `skills/diffdock/SKILL.md`
- **Domain:** Molecular Docking
- **Triggers:** DiffDock, molecular docking, binding pose, blind docking, protein-ligand docking, SMILES docking
- **Summary:** Diffusion-based blind protein-ligand docking — no binding pocket specification required. Generates multiple ranked poses with confidence scores. Note: confidence = pose accuracy, not binding affinity.

### evo2 — DNA Foundation Model
- **Path:** `skills/evo2/SKILL.md`
- **Domain:** Genomics
- **Triggers:** Evo 2, Evo2, DNA model, genomic language model, DNA variant scoring, DNA generation, genome-scale context
- **Summary:** DNA foundation model (Arc Institute) with up to 1M base pair context. Single-nucleotide variant scoring, sequence generation, genomic embeddings. **Not a protein model** — for protein tasks use ESM2, ESM-C, or ProtT5.

### rnafm — RNA Embeddings & Structure
- **Path:** `skills/rnafm/SKILL.md`
- **Domain:** Genomics
- **Triggers:** RNA-FM, RNA foundation model, ncRNA, RNA embeddings, RNA secondary structure, mRNA-FM
- **Summary:** RNA embeddings and secondary structure prediction. Two variants: RNA-FM (23M ncRNA sequences, 640-dim) and mRNA-FM (45M mRNA CDS, 1280-dim, 3-mer tokenization). Max 1024 nt.

### scgpt — Single-Cell Biology
- **Path:** `skills/scgpt/SKILL.md`
- **Domain:** Single-Cell Biology
- **Triggers:** scGPT, single-cell, scRNA-seq, cell type annotation, perturbation prediction, batch integration, cell embeddings, gene regulatory networks
- **Summary:** Foundation model trained on 33M human cells (Wang Lab). Cell embeddings, type annotation, perturbation response prediction, multi-batch integration, reference mapping, gene regulatory network inference. Input: AnnData h5ad files.
