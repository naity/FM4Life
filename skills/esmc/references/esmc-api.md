# ESM-C API Reference

> Adapted from K-Dense-AI/claude-scientific-skills (MIT License).
> Enhanced with hidden dimension table, FAISS integration, HuggingFace availability notes,
> and corrected output field names.

## Model Architecture

| Model | Params | Layers | Hidden dim | Inference speed vs ESM2-650M |
|---|---|---|---|---|
| `esmc-300m` | 300M | 30 | 960 | ~4× faster |
| `esmc-600m` | 600M | 36 | 1152 | ~3× faster |
| `esmc-6b` | 6B | 80 | 2560 | ~1.5× faster |

**Key improvements over ESM2:** optimized attention mechanisms, better training procedure, no [CLS]/[EOS] tokens in output, more efficient memory layout.

**HuggingFace availability:** models are also published as `evolutionaryscale/esmc-300m-2024-12` and `esmc-600m-2024-12` if you prefer the transformers ecosystem, but the `esm` SDK is the primary supported API.

## Core API

### Loading

```python
from esm.models.esmc import ESMC

model = ESMC.from_pretrained("esmc-600m").to("cuda").eval()

# Half precision for memory efficiency (~50% less, minimal quality loss)
model = ESMC.from_pretrained("esmc-600m").to("cuda").half().eval()
```

### Single Sequence Embedding

```python
from esm.sdk.api import ESMProtein
import torch.nn.functional as F

protein = ESMProtein(sequence="MPRTKEINDAGLIVHSPQWFYK")
protein_tensor = model.encode(protein)
output = model.forward(protein_tensor)

# output.embeddings: (1, seq_len, hidden_dim) — residue-only, NO special tokens
per_residue  = output.embeddings[0]                              # (L, hidden_dim)
per_sequence = per_residue.mean(dim=0)                           # (hidden_dim,)
per_seq_norm = F.normalize(per_sequence.unsqueeze(0), dim=-1)   # L2 normalized (1, D)
```

**Unlike ESM2,** you do not need to slice `[1:-1]` to remove special tokens. `output.embeddings[0]` is already residue-only.

### Logits (Per-Position Amino Acid Predictions)

```python
logits = model.logits(output)  # (1, seq_len, vocab_size=64)
# Useful for pseudo-likelihood scoring or masked language model applications
```

## Batch Processing

### Basic batch loop

```python
def get_embeddings(model, sequences):
    """Mean-pooled per-sequence embeddings."""
    import torch
    from esm.sdk.api import ESMProtein
    embeddings = []
    for seq in sequences:
        protein = ESMProtein(sequence=seq)
        output = model.forward(model.encode(protein))
        emb = output.embeddings[0].mean(dim=0).detach().float()
        embeddings.append(emb)
    return torch.stack(embeddings)  # (N, hidden_dim)
```

### Length-sorted batch loop (efficient for variable-length sets)

Grouping similar-length sequences reduces wasted compute from padding:

```python
def get_embeddings_sorted(model, sequences, batch_size=32):
    import torch
    from esm.sdk.api import ESMProtein

    # Sort by length, remember original order
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    results = [None] * len(sequences)

    batch_indices, batch_seqs = [], []
    for idx in order:
        batch_indices.append(idx)
        batch_seqs.append(sequences[idx])

        if len(batch_seqs) >= batch_size:
            proteins = [ESMProtein(sequence=s) for s in batch_seqs]
            for i, p in zip(batch_indices, proteins):
                output = model.forward(model.encode(p))
                results[i] = output.embeddings[0].mean(0).detach().float()
            batch_indices, batch_seqs = [], []

    for idx, seq in zip(batch_indices, batch_seqs):
        output = model.forward(model.encode(ESMProtein(sequence=seq)))
        results[idx] = output.embeddings[0].mean(0).detach().float()

    return torch.stack(results)
```

## Common Use Cases

### Similarity Search with FAISS

For large-scale search (>10k sequences):

```python
import faiss
import numpy as np
import torch.nn.functional as F

# Build index
embeddings = get_embeddings(model, database_sequences)                # (N, D)
embeddings_norm = F.normalize(embeddings, dim=-1).numpy().astype("float32")

d = embeddings_norm.shape[1]
index = faiss.IndexFlatIP(d)   # inner product = cosine similarity when normalized
index.add(embeddings_norm)

# Query
query_emb = F.normalize(get_embeddings(model, [query_seq]), dim=-1).numpy().astype("float32")
distances, indices = index.search(query_emb, k=10)  # top-10 nearest
results = [(database_sequences[i], distances[0][j]) for j, i in enumerate(indices[0])]
```

### Embedding Cache

For datasets queried repeatedly:

```python
import hashlib, pickle
from pathlib import Path

class EmbeddingCache:
    def __init__(self, path="embeddings_cache.pkl"):
        self.path = Path(path)
        self.cache = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}

    def get(self, sequence):
        return self.cache.get(hashlib.md5(sequence.encode()).hexdigest())

    def set(self, sequence, embedding):
        self.cache[hashlib.md5(sequence.encode()).hexdigest()] = embedding

    def save(self):
        self.path.write_bytes(pickle.dumps(self.cache))

cache = EmbeddingCache()

def get_embedding_cached(model, sequence):
    cached = cache.get(sequence)
    if cached is not None:
        return cached
    protein = ESMProtein(sequence=sequence)
    emb = model.forward(model.encode(protein)).embeddings[0].mean(0).detach().float()
    cache.set(sequence, emb)
    return emb

# Save when done
cache.save()
```

### Per-Residue Analysis

```python
sequence = "MPRTKEINDAGLIVHSPQWFYK"
protein = ESMProtein(sequence=sequence)
output = model.forward(model.encode(protein))

# Full per-residue embedding matrix
residue_embs = output.embeddings[0]  # (L, hidden_dim)

# Example: which residue is most "unusual" compared to the sequence average?
seq_mean = residue_embs.mean(dim=0, keepdim=True)
deviations = (residue_embs - seq_mean).norm(dim=-1)  # (L,)
most_unusual = deviations.argmax().item()
print(f"Most unusual residue: {sequence[most_unusual]} at position {most_unusual + 1}")
```

### Fine-Tuning ESM-C

```python
import torch, torch.optim as optim, torch.nn as nn
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein

model = ESMC.from_pretrained("esmc-300m").to("cuda")
# Unfreeze all parameters
for p in model.parameters():
    p.requires_grad = True

head = nn.Linear(960, 1).to("cuda")  # 960 = esmc-300m hidden dim
optimizer = optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-5)

for sequences, targets in dataloader:
    optimizer.zero_grad()
    embeddings = []
    for seq in sequences:
        protein = ESMProtein(sequence=seq)
        out = model.forward(model.encode(protein))
        embeddings.append(out.embeddings[0].mean(0))
    preds = head(torch.stack(embeddings))
    loss = nn.functional.mse_loss(preds.squeeze(), targets.to("cuda"))
    loss.backward()
    optimizer.step()
```

### Attention Visualization

```python
def get_attention_weights(model, sequence):
    """Extract per-layer attention weights for interpretability."""
    protein = ESMProtein(sequence=sequence)
    tensor = model.encode(protein)
    output = model.forward(tensor, output_attentions=True)
    return output.attentions   # list of (1, n_heads, L, L) tensors, one per layer

attentions = get_attention_weights(model, "MPRTKEINDAGLIVHSP")
# Last layer, head 0 attention pattern:
last_layer_attn = attentions[-1][0, 0].detach().cpu().numpy()
```

## Comparison with ESM2

| | ESM2-650M (`transformers`) | ESM-C 600M (`esm` SDK) |
|---|---|---|
| Output field | `outputs.last_hidden_state` | `output.embeddings` |
| Special token handling | slice `[1:-1]` | no slicing needed |
| Variant scoring | `EsmForMaskedLM` | not available |
| Contact prediction | via `fair-esm` | not available |
| ESMFold | `EsmForProteinFolding` | not available |
| Token classification | `EsmForTokenClassification` | not available |
| Inference speed | 1× | ~3× faster |
| Embedding quality | good | better |

## HDF5 Saving / Loading

For large embedding datasets:

```python
import h5py, numpy as np

embeddings = get_embeddings(model, sequences)  # (N, D)

# Save
with h5py.File("embeddings.h5", "w") as f:
    for seq_id, emb in zip(seq_ids, embeddings):
        f.create_dataset(seq_id, data=emb.numpy())

# Load
with h5py.File("embeddings.h5", "r") as f:
    emb = torch.from_numpy(f[seq_id][:])
```

## Citation

```
ESM Cambrian (2024). EvolutionaryScale.
https://www.evolutionaryscale.ai/blog/esm-cambrian
```
