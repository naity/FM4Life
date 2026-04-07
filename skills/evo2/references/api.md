# Evo2 API Reference

---

## Model Class: `Evo2`

```python
from evo2 import Evo2

model = Evo2(model_name='evo2_7b', local_path=None)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | str | required | Checkpoint name (see table in SKILL.md) |
| `local_path` | str or None | None | Path to local weights; if None, downloads from HuggingFace |

**Attributes:**
- `model.model` — StripedHyena2 backbone (PyTorch module)
- `model.tokenizer` — `CharLevelTokenizer` (vocab 512)

**HuggingFace checkpoint map:**
```python
{
    'evo2_40b':              'arcinstitute/evo2_40b',
    'evo2_20b':              'arcinstitute/evo2_20b',
    'evo2_7b':               'arcinstitute/evo2_7b',
    'evo2_7b_262k':          'arcinstitute/evo2_7b_262k',
    'evo2_7b_base':          'arcinstitute/evo2_7b_base',
    'evo2_1b_base':          'arcinstitute/evo2_1b_base',
    'evo2_40b_base':         'arcinstitute/evo2_40b_base',
    'evo2_7b_microviridae':  'evo-design/evo-2-7b-8k-microviridae',
}
```

---

## Forward Pass

```python
logits, embeddings = model(
    input_ids,
    return_embeddings=False,
    layer_names=None,
)
```

| Parameter | Type | Description |
|---|---|---|
| `input_ids` | `torch.Tensor` shape `(B, L)` dtype `int` | Tokenized sequences on the correct device |
| `return_embeddings` | bool | If True, collect hidden states from `layer_names` |
| `layer_names` | `List[str]` or None | Layer keys to extract (e.g. `['blocks.28.mlp.l3']`) |

**Returns:** `(logits, embeddings_dict)`
- `logits`: shape `(B, L, 512)` — next-token log-probabilities at each position
- `embeddings_dict`: `{layer_name: tensor of shape (B, L, hidden_dim)}` — empty dict if `return_embeddings=False`

**Tokenizing:**
```python
import torch

def tokenize(model, seq: str, device='cuda:0') -> torch.Tensor:
    return torch.tensor(
        model.tokenizer.tokenize(seq),
        dtype=torch.int,
    ).unsqueeze(0).to(device)
```

**Inspecting available layers:**
```python
# List all layer keys
for name, _ in model.model.named_modules():
    print(name)

# Typical layer structure (7B, 32 layers):
# blocks.0  ...  blocks.31
# blocks.28.mlp.l3   ← recommended embedding layer
# blocks.31          ← last attention layer (index 31 = attention)
```

Attention layers: indices 3, 10, 17, 24, 31. All others are Hyena convolution blocks.

---

## Scoring API

### `model.score_sequences()`

```python
scores = model.score_sequences(
    seqs=['ACGTACGT', 'ACGTACGA'],
    batch_size=1,
    prepend_bos=False,
    reduce_method='mean',
    average_reverse_complement=False,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `seqs` | `List[str]` | required | DNA sequences (uppercase ACGT) |
| `batch_size` | int | 1 | Sequences per GPU batch |
| `prepend_bos` | bool | False | Prepend beginning-of-sequence token |
| `reduce_method` | str | `'mean'` | `'mean'` or `'sum'` over positions |
| `average_reverse_complement` | bool | False | Average score with reverse complement |

**Returns:** `List[float]` — one score per sequence (mean or sum log-likelihood). More positive = more likely.

**Recommendation:** Use `average_reverse_complement=True` for coding sequences and regulatory elements. Use `reduce_method='mean'` when comparing sequences of different lengths.

### `evo2.scoring.score_sequences()`

Lower-level function with device control:

```python
from evo2.scoring import score_sequences

scores = score_sequences(
    seqs=['ACGTACGT'],
    model=model.model,
    tokenizer=model.tokenizer,
    batch_size=1,
    prepend_bos=False,
    reduce_method='mean',
    device='cuda:0',
)
```

### `evo2.scoring.score_sequences_rc()`

Explicitly averages forward and reverse complement scores:

```python
from evo2.scoring import score_sequences_rc

scores = score_sequences_rc(
    seqs=['ACGTACGT'],
    model=model.model,
    tokenizer=model.tokenizer,
    batch_size=1,
    prepend_bos=False,
    reduce_method='mean',
    device='cuda:0',
)
```

---

## Positional Analysis

### `evo2.scoring.positional_entropies()`

Per-nucleotide Shannon entropy of the model's predicted distribution. High entropy = model is uncertain about that position.

```python
from evo2.scoring import positional_entropies
import numpy as np

entropies = positional_entropies(
    seqs=['ACGTACGT'],
    model=model.model,
    tokenizer=model.tokenizer,
    prepend_bos=False,
    device='cuda:0',
)
# Returns: List[np.ndarray], each of shape (seq_len,)

e = entropies[0]
print(f"Mean entropy: {e.mean():.3f}")
print(f"High-entropy positions (>2.0 bits): {np.where(e > 2.0)[0]}")
```

Entropy in bits. Maximum entropy for 4 nucleotides = 2.0 bits (uniform distribution). Low-complexity or repetitive regions tend to have low entropy; constrained functional sites tend to have low entropy too.

### `evo2.scoring.score_perplexity_along_sequence()`

Perplexity (exponentiated per-token cross-entropy) at each position:

```python
from evo2.scoring import score_perplexity_along_sequence

perplexity = score_perplexity_along_sequence(
    model=model,
    seq='ACGTACGTACGT',
    reverse_complement=True,
    entropy=False,  # True → return entropy instead of perplexity
)
# Returns: np.ndarray shape (seq_len,)
```

---

## Generation

### `model.generate()`

```python
generated_seqs, scores = model.generate(
    prompt_seqs=['ACGTACGT'],
    n_tokens=500,
    temperature=1.0,
    top_k=4,
    top_p=1.0,
    batched=True,
    cached_generation=True,
    verbose=1,
    force_prompt_threshold=None,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `prompt_seqs` | `List[str]` | required | Starting sequences (prompts) |
| `n_tokens` | int | 500 | Number of new tokens to generate |
| `temperature` | float | 1.0 | Sampling temperature (0 = greedy) |
| `top_k` | int | 4 | Top-k filtering (4 = biological bases; use higher for more diversity) |
| `top_p` | float | 1.0 | Nucleus sampling threshold |
| `batched` | bool | True | Batch prompts together |
| `cached_generation` | bool | True | Use KV cache for faster generation |
| `verbose` | int | 1 | Print progress |
| `force_prompt_threshold` | int or None | None | Teacher-force the prompt if longer than this |

**Returns:** `(List[str], List[float])` — (generated sequences including prompt, per-sequence log-likelihood scores)

**Temperature guidance:**
| Temperature | Behavior |
|---|---|
| 0.0 | Greedy (deterministic, highest-likelihood path) |
| 0.7–1.0 | Balanced diversity and quality |
| 1.5–2.0 | High diversity, lower per-sequence quality |

**`top_k=4`** restricts sampling to A/C/G/T (the 4 biological nucleotides). Use a higher value if you want to include N or other IUPAC codes, though this is rarely needed.

---

## Embeddings

### Single sequence

```python
import torch

def get_embedding(model, seq: str, layer='blocks.28.mlp.l3', device='cuda:0'):
    """Mean-pooled sequence embedding from specified layer."""
    input_ids = torch.tensor(
        model.tokenizer.tokenize(seq),
        dtype=torch.int,
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        _, emb_dict = model(
            input_ids,
            return_embeddings=True,
            layer_names=[layer],
        )

    per_token = emb_dict[layer][0]       # (seq_len, hidden_dim)
    return per_token.mean(dim=0).cpu()   # (hidden_dim,)
```

### Batch embedding

```python
def get_embeddings_batch(model, sequences, layer='blocks.28.mlp.l3', device='cuda:0'):
    """Mean-pooled embeddings for a list of sequences (variable length, no padding needed)."""
    results = []
    for seq in sequences:
        emb = get_embedding(model, seq, layer=layer, device=device)
        results.append(emb)
    return torch.stack(results)   # (N, hidden_dim)
```

Evo2 processes sequences one at a time in the embedding loop above because sequences can vary in length and the architecture doesn't use the typical padding approach. For fixed-length sequences, batching via `input_ids` directly is more efficient.

### Hidden dimensions by model

| Model | hidden_dim |
|---|---|
| `evo2_1b_base` | 2048 |
| `evo2_7b` / `evo2_7b_base` / `evo2_7b_262k` | 4096 |
| `evo2_20b` | 5120 |
| `evo2_40b` | 8192 |

### Recommended layers for downstream tasks

| Use case | Recommended layer |
|---|---|
| General genomics (default) | `blocks.28.mlp.l3` |
| Chromatin / epigenomics | `blocks.28.mlp.l3` |
| Variant effect proxy | `blocks.28.mlp.l3` |
| Sequence generation internals | `blocks.31` (last) |
| Attention-based analysis | `blocks.31` |

---

## Variant Effect Prediction Workflow

### Single variant

```python
from evo2 import Evo2

model = Evo2('evo2_7b')

# Sequence context around the variant (e.g., 200bp window)
ref_seq = "ACGTACGT..." * 25   # 200 bp
var_seq = list(ref_seq)
var_seq[100] = 'A'             # T→A at position 100
var_seq = "".join(var_seq)

scores = model.score_sequences(
    [ref_seq, var_seq],
    batch_size=2,
    reduce_method='mean',
    average_reverse_complement=True,
)
delta = scores[1] - scores[0]
print(f"Δlog-likelihood (var - ref): {delta:.4f}")
```

### All SNVs at a position

```python
def score_all_snvs(model, sequence, position, flanking=200):
    """
    Score all 3 non-reference SNVs at `position`.

    Args:
        sequence: Full reference sequence (any length)
        position: 0-indexed position to mutagenize
        flanking: Nucleotides of context on each side (default 200)

    Returns:
        dict mapping alt_base → delta_log_likelihood
    """
    start = max(0, position - flanking)
    end   = min(len(sequence), position + flanking + 1)
    local_pos = position - start

    context = sequence[start:end]
    ref_base = context[local_pos]

    seqs = [context]
    alts = []
    for alt in 'ACGT':
        if alt != ref_base:
            mut = list(context)
            mut[local_pos] = alt
            seqs.append("".join(mut))
            alts.append(alt)

    scores = model.score_sequences(seqs, batch_size=4,
                                   reduce_method='mean',
                                   average_reverse_complement=True)
    ref_score = scores[0]
    return {alt: s - ref_score for alt, s in zip(alts, scores[1:])}
```

### Saturation mutagenesis over a window

```python
import pandas as pd

def saturation_mutagenesis(model, sequence, start, end, flanking=150):
    """
    Score all SNVs in sequence[start:end].

    Returns:
        DataFrame with columns: position, ref, alt, delta_ll
    """
    rows = []
    for pos in range(start, end):
        ref = sequence[pos]
        ctx_start = max(0, pos - flanking)
        ctx_end   = min(len(sequence), pos + flanking + 1)
        local_pos = pos - ctx_start
        context   = sequence[ctx_start:ctx_end]

        seqs = []
        alts = []
        for alt in 'ACGT':
            if alt == ref:
                continue
            mut = list(context); mut[local_pos] = alt
            seqs.append("".join(mut))
            alts.append(alt)

        # Score all 3 variants + reference in one batch
        ref_score = model.score_sequences(
            [context], batch_size=1, reduce_method='mean',
            average_reverse_complement=True,
        )[0]
        var_scores = model.score_sequences(
            seqs, batch_size=3, reduce_method='mean',
            average_reverse_complement=True,
        )

        for alt, sc in zip(alts, var_scores):
            rows.append({'position': pos, 'ref': ref, 'alt': alt,
                         'delta_ll': sc - ref_score})

    return pd.DataFrame(rows)


df = saturation_mutagenesis(model, sequence, start=100, end=200)
print(df.sort_values('delta_ll').head(10))   # most deleterious variants
```

---

## Working with FASTA Files

```python
from Bio import SeqIO

def load_fasta(path: str) -> list[tuple[str, str]]:
    """Load a FASTA file. Returns list of (id, sequence) tuples."""
    return [(rec.id, str(rec.seq).upper()) for rec in SeqIO.parse(path, "fasta")]

seqs = load_fasta("regulatory_elements.fasta")
ids   = [s[0] for s in seqs]
seqs_ = [s[1] for s in seqs]

scores = model.score_sequences(seqs_, batch_size=4, reduce_method='mean')
for id_, sc in zip(ids, scores):
    print(f"{id_}: {sc:.4f}")
```

---

## Saving Embeddings (HDF5 and numpy)

```python
import numpy as np
import h5py

embeddings = get_embeddings_batch(model, sequences).numpy()

# Save as numpy
np.save("embeddings.npy", embeddings)

# Save as HDF5 with sequence IDs
with h5py.File("embeddings.h5", "w") as f:
    for seq_id, emb in zip(ids, embeddings):
        f.create_dataset(seq_id, data=emb)
```

---

## FAISS Similarity Search

```python
import faiss
import numpy as np
import torch.nn.functional as F

embeddings = get_embeddings_batch(model, sequences)
emb_np = F.normalize(embeddings, dim=-1).numpy().astype(np.float32)

dim = emb_np.shape[1]
index = faiss.IndexFlatIP(dim)   # inner product on L2-normalized = cosine
index.add(emb_np)

# Query
query_emb = get_embedding(model, query_seq).unsqueeze(0)
query_np = F.normalize(query_emb, dim=-1).numpy().astype(np.float32)

distances, indices = index.search(query_np, k=10)
for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
    print(f"  {rank+1}. {ids[idx]}  similarity={dist:.4f}")
```

---

## Generating Novel Genomic Sequences

### Promoter design

```python
# Start with a core promoter motif and extend
core_promoter = "TATAAA"    # TATA-box
generated, scores = model.generate(
    prompt_seqs=[core_promoter],
    n_tokens=300,
    temperature=0.8,
    top_k=4,
)
print(f"Generated promoter region: {generated[0]}")
```

### Constrained generation with multiple seeds

```python
import torch

prompts = ["ATGAAACCC"] * 5   # same prompt, 5 different samples via randomness
generated, scores = model.generate(
    prompt_seqs=prompts,
    n_tokens=300,
    temperature=1.0,
    top_k=4,
)

# Score and rank
scored = sorted(zip(scores, generated), reverse=True)
for rank, (sc, seq) in enumerate(scored):
    print(f"Rank {rank+1}: score={sc:.4f}  seq={seq[:30]}...")
```

---

## Fine-tuning

Evo2 can be fine-tuned using the **Savanna** framework (open-source, from Arc Institute) or via NVIDIA BioNemo:

```bash
# Savanna fine-tuning: https://github.com/hazyresearch/savanna
git clone https://github.com/hazyresearch/savanna
```

For standard downstream tasks (classification, regression from embeddings), freeze the backbone and train only a linear/MLP head:

```python
import torch.nn as nn

class GenomicClassifier(nn.Module):
    def __init__(self, evo2_model, hidden_dim=4096, num_classes=2):
        super().__init__()
        self.evo2 = evo2_model
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )
        # Freeze backbone
        for p in self.evo2.model.parameters():
            p.requires_grad = False

    def forward(self, seqs, device='cuda:0'):
        embs = []
        for seq in seqs:
            input_ids = torch.tensor(
                self.evo2.tokenizer.tokenize(seq),
                dtype=torch.int,
            ).unsqueeze(0).to(device)
            _, emb_dict = self.evo2(
                input_ids,
                return_embeddings=True,
                layer_names=['blocks.28.mlp.l3'],
            )
            embs.append(emb_dict['blocks.28.mlp.l3'][0].mean(0))
        return self.head(torch.stack(embs))
```

---

## Deployment

### NVIDIA Hosted API (no install required)

```python
import requests

headers = {"Authorization": "Bearer $API_KEY", "Content-Type": "application/json"}
payload = {
    "sequence": "ACGTACGT",
    "model": "evo2-40b",
}
response = requests.post("https://health.api.nvidia.com/v1/biology/arc/evo2-40b/generate",
                         json=payload, headers=headers)
```

See https://build.nvidia.com/arc/evo2-40b for interactive API explorer and key provisioning.

### NVIDIA NIM (self-hosted container)

```bash
docker run -it --rm --gpus all \
  -e NGC_API_KEY=$NGC_API_KEY \
  -p 8000:8000 \
  nvcr.io/nim/arc/evo2-7b:latest
```

Documentation: https://docs.nvidia.com/nim/bionemo/evo2/latest/overview.html
