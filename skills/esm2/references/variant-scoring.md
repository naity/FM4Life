# ESM2 Variant Effect Scoring — Reference

## Background

ESM2 can score the fitness effect of mutations zero-shot — no labeled data required. The standard approach is **masked marginals**: mask the position of interest, run a forward pass, and read out the log-probability of each amino acid at that position. The variant score is:

```
score(wt→mut) = log P(mut | context) − log P(wt | context)
```

Positive score = model prefers the mutant; negative = model prefers wild-type.

## Scanning All Single-Site Mutations

To build a full mutation landscape (all L × 20 scores):

```python
from transformers import EsmTokenizer, EsmForMaskedLM
import torch
import torch.nn.functional as F
import pandas as pd

model_name = "facebook/esm2_t33_650M_UR50D"
tokenizer = EsmTokenizer.from_pretrained(model_name)
model = EsmForMaskedLM.from_pretrained(model_name).eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

def scan_all_mutations(sequence: str, batch_size: int = 32) -> pd.DataFrame:
    """
    Score all single-site mutations in a sequence.
    Returns a DataFrame with columns: position, wt, mut, score.
    """
    L = len(sequence)
    records = []

    # Build one masked sequence per position, batch them
    masked_seqs = []
    for i in range(L):
        masked = list(sequence)
        masked[i] = tokenizer.mask_token
        masked_seqs.append("".join(masked))

    for batch_start in range(0, L, batch_size):
        batch_seqs = masked_seqs[batch_start:batch_start + batch_size]
        inputs = tokenizer(batch_seqs, return_tensors="pt", padding=True).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits  # (batch, max_len+2, vocab)

        for j, pos in enumerate(range(batch_start, min(batch_start + batch_size, L))):
            # +1 offset for [CLS] token
            log_probs = F.log_softmax(logits[j, pos + 1], dim=-1)
            wt_aa = sequence[pos]
            wt_id = tokenizer.convert_tokens_to_ids(wt_aa)

            for mut_aa in AMINO_ACIDS:
                if mut_aa == wt_aa:
                    continue
                mut_id = tokenizer.convert_tokens_to_ids(mut_aa)
                score = (log_probs[mut_id] - log_probs[wt_id]).item()
                records.append({
                    "position": pos + 1,  # 1-indexed
                    "wt": wt_aa,
                    "mut": mut_aa,
                    "mutation": f"{wt_aa}{pos + 1}{mut_aa}",
                    "score": score,
                })

    return pd.DataFrame(records)

# Example
df = scan_all_mutations("MKTAYIAKQRQISFVK")
print(df.sort_values("score", ascending=False).head(10))
```

## Scoring a List of Named Variants

```python
def score_variants(sequence: str, variants: list[str]) -> dict[str, float]:
    """
    Score a list of mutations in 'A123G' format (wt + 1-indexed pos + mut).
    """
    results = {}
    for variant in variants:
        wt_aa = variant[0]
        mut_aa = variant[-1]
        pos = int(variant[1:-1]) - 1  # convert to 0-indexed

        masked = list(sequence)
        masked[pos] = tokenizer.mask_token
        masked_seq = "".join(masked)

        inputs = tokenizer(masked_seq, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits

        log_probs = F.log_softmax(logits[0, pos + 1], dim=-1)
        wt_id = tokenizer.convert_tokens_to_ids(wt_aa)
        mut_id = tokenizer.convert_tokens_to_ids(mut_aa)
        results[variant] = (log_probs[mut_id] - log_probs[wt_id]).item()

    return results

scores = score_variants("MKTAYIAKQRQISFVK", ["A2G", "K1R", "T3S"])
for mut, s in scores.items():
    print(f"{mut}: {s:.3f}")
```

## Multi-Mutant Scoring (Additive Approximation)

For combinations of mutations, the simplest approach is to sum single-site scores (additive model). This is an approximation — it ignores epistasis but is fast and often accurate enough:

```python
def score_multi_mutant(sequence: str, mutations: list[str]) -> float:
    """Sum of individual masked marginal scores (additive approximation)."""
    return sum(score_variants(sequence, [m])[m] for m in mutations)

# Example: double mutant A2G + K4R
combo_score = score_multi_mutant("MKTAYIAKQRQISFVK", ["A2G", "K4R"])
```

For a more accurate multi-mutant score, use the **wild-type marginal** approach: mask all mutant positions simultaneously and score together (see ESM1v paper for details).

## Comparison: ESM2 vs ESM-1v

| | ESM2 | ESM-1v |
|---|---|---|
| Architecture | Encoder, trained on UR50 | Encoder, trained on UR90 |
| Purpose | General-purpose PLM | Specifically optimized for variant prediction |
| HuggingFace | `facebook/esm2_*` | Available via `fair-esm` package |
| Benchmark performance | Good | Slightly better on DMS benchmarks |
| Recommendation | Use ESM2 for convenience; ESM-1v for best accuracy on variant tasks |

ESM-1v via fair-esm:
```python
import esm

# ESM-1v is an ensemble of 5 models
models = []
for i in range(1, 6):
    model, alphabet = esm.pretrained.esm1v_t33_650M_UR90S(i)
    models.append(model.eval())

# Average scores across ensemble for better accuracy
```

## Visualizing a Mutation Landscape

```python
import matplotlib.pyplot as plt
import numpy as np

df = scan_all_mutations(sequence)
pivot = df.pivot(index="mut", columns="position", values="score")

fig, ax = plt.subplots(figsize=(max(8, len(sequence) * 0.5), 6))
im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(len(sequence)))
ax.set_xticklabels([f"{aa}{i+1}" for i, aa in enumerate(sequence)], rotation=90, fontsize=8)
ax.set_yticks(range(len(AMINO_ACIDS)))
ax.set_yticklabels(AMINO_ACIDS)
plt.colorbar(im, label="log P(mut) - log P(wt)")
ax.set_title("ESM2 Zero-Shot Mutation Landscape")
plt.tight_layout()
plt.savefig("mutation_landscape.png", dpi=150)
```

## Notes on Accuracy

- ESM2 scores correlate well with experimental fitness in deep mutational scanning (DMS) datasets
- Performance varies by protein family — models trained on proteins well-represented in UniRef50 perform better
- For proteins with known structure, structure-conditioned models (ESM-IF1, ProteinMPNN) can outperform sequence-only scoring
- Always validate against any available experimental data before using scores for experimental prioritization
