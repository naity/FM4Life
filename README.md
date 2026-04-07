<div align="center">
  <img src="assets/logo.svg" alt="FM4Life — Skills for Life Science Foundation Models" width="100%"/>
</div>

<br/>

<div align="center">

Getting started with a new bio foundation model usually means digging through papers, GitHub issues, and scattered notebooks just to write your first 10 lines of code.

### FM4Life bridges that gap.

[![Skills](https://img.shields.io/badge/skills-15-4A9EFF?style=flat-square)](#skills)
[![Domains](https://img.shields.io/badge/domains-6-7C3AED?style=flat-square)](#skills)
[![License](https://img.shields.io/badge/license-MIT-22c55e?style=flat-square)](LICENSE)

</div>

15 skills across **protein language models**, **structure prediction**, **protein design**, **molecular docking**, **genomics**, and **single-cell biology** — each bundling installation, API reference, input/output formats, common gotchas, and working scripts so your AI coding agent can pick up any model instantly.

---

## How it works

Tell your agent what you want to do. It reads the skill and handles the rest — installation, model selection, batching, output parsing, all of it.

> **You:** "Embed these 500 protein sequences and cluster them by similarity."
>
> Agent loads the `esm2` skill — picks the right model size, extracts per-sequence embeddings, handles batching and GPU memory — returns embeddings ready for clustering.

Each skill follows the same structure:

```
skills/<model>/
├── SKILL.md          ← overview, installation, core usage, key parameters
├── references/*.md   ← detailed API / CLI reference, format specs, gotchas
└── scripts/*.py      ← ready-to-run helper scripts
```

---

## Getting started

Clone the repo and point your AI coding agent at a skill:

**Use a specific skill** — when you know which model you need:
> "Read `skills/esm2/SKILL.md` and embed these protein sequences for clustering."

**Let the agent choose** — when you're not sure which model fits:
> "Read `SKILLS.md` and help me predict where this drug binds to my protein."

[`SKILLS.md`](SKILLS.md) is a master index the agent reads to match your task to the right model automatically. Works with any AI coding agent that supports skills — [Claude Code](https://claude.ai/code), [Kiro](https://kiro.dev), and others.

---

## Skills

### 🧪 Protein Language Models

| Skill | Model | What it does | Paper |
|---|---|---|---|
| [`esm2`](skills/esm2/) | ESM-2 (Meta FAIR) | Protein embeddings · zero-shot variant scoring · ESMFold | Science 2023 |
| [`esm3`](skills/esm3/) | ESM-3 (EvolutionaryScale) | Multimodal protein generation (sequence + structure + function) | Science 2025 |
| [`esmc`](skills/esmc/) | ESM-C (EvolutionaryScale) | Fast protein embeddings via API | 2024 |
| [`prott5`](skills/prott5/) | ProtT5 (Elnaggar et al.) | Protein embeddings from a T5 architecture | TPAMI 2022 |
| [`prostt5`](skills/prostt5/) | ProstT5 (Heinzinger et al.) | Structure-to-sequence translation · 3Di token generation | Bioinformatics 2023 |

### 🏛️ Structure Prediction

| Skill | Model | What it does | Paper |
|---|---|---|---|
| [`alphafold`](skills/alphafold/) | AlphaFold 2 (DeepMind) | Protein structure prediction · AFDB lookup · ColabFold | Nature 2021 |
| [`alphafold3`](skills/alphafold3/) | AlphaFold 3 (Google DeepMind) | Protein / RNA / DNA / ligand complex prediction | Nature 2024 |
| [`boltz`](skills/boltz/) | Boltz-2 (MIT) | Structure + binding affinity prediction | 2024 |
| [`chai1`](skills/chai1/) | Chai-1 (Chai Discovery) | Biomolecular structure prediction · commercial-friendly (Apache 2.0) | 2024 |

### ✏️ Protein Design

| Skill | Model | What it does | Paper |
|---|---|---|---|
| [`rfdiffusion`](skills/rfdiffusion/) | RFdiffusion (Baker Lab) | De novo backbone generation · motif scaffolding · binder design · symmetric oligomers | Nature 2023 |
| [`proteinmpnn`](skills/proteinmpnn/) | ProteinMPNN (Baker Lab) | Inverse folding — design sequences for a given backbone | Science 2022 |

### 🎯 Molecular Docking

| Skill | Model | What it does | Paper |
|---|---|---|---|
| [`diffdock`](skills/diffdock/) | DiffDock (Corso et al.) | Diffusion-based blind protein-ligand docking · ranked binding poses | ICLR 2023 |

### 🧬 Genomics & Nucleotide Models

| Skill | Model | What it does | Paper |
|---|---|---|---|
| [`evo2`](skills/evo2/) | Evo 2 (Arc Institute) | DNA foundation model · variant scoring · generation · up to 1M bp context | 2025 |
| [`rnafm`](skills/rnafm/) | RNA-FM (ml4bio) | RNA embeddings · secondary structure prediction · mRNA-FM variant | Nature Methods 2024 |

### 🧫 Single-Cell Biology

| Skill | Model | What it does | Paper |
|---|---|---|---|
| [`scgpt`](skills/scgpt/) | scGPT (Wang Lab) | Cell embeddings · type annotation · perturbation prediction · batch integration | Nature Methods 2024 |

---

## Quick reference

| I want to... | Use |
|---|---|
| Embed protein sequences for ML | `esm2` · `esmc` · `prott5` |
| Predict protein structure | `alphafold` · `alphafold3` · `boltz` · `chai1` |
| Predict a protein-ligand complex | `alphafold3` · `boltz` · `chai1` |
| Predict binding affinity | `boltz` |
| Dock a small molecule to a protein | `diffdock` |
| Score protein mutations (zero-shot) | `esm2` · `esm3` |
| Score DNA variants | `evo2` |
| Design a new protein backbone | `rfdiffusion` |
| Design sequences for a backbone | `proteinmpnn` |
| Design a protein binder end-to-end | `rfdiffusion` → `proteinmpnn` → `alphafold` |
| Embed RNA sequences | `rnafm` |
| Predict RNA secondary structure | `rnafm` |
| Analyze scRNA-seq / annotate cells | `scgpt` |
| Predict perturbation responses | `scgpt` |
| Generate DNA sequences | `evo2` |

---

## Contributing

Contributions welcome — new skills, corrections, better scripts, or improved reference docs.

To add a skill, follow the structure in any existing skill directory. The `SKILL.md` frontmatter (`name`, `description`, `license`, `metadata`) is required; the `description` field should list trigger keywords so the agent knows when to load the skill.

Open an issue to propose a model before building — helps avoid duplicated effort.

---

<div align="center">
<sub>Built with <a href="https://claude.ai/code">Claude Code</a></sub>
</div>
