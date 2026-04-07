# RNA-FM API Reference

---

## Installation

```bash
pip install rna-fm
```

Or from source:
```bash
git clone https://github.com/ml4bio/RNA-FM.git
cd RNA-FM
conda env create -f environment.yml
conda activate RNA-FM
pip install -e ./redevelop
```

---

## Model Loading

### `fm.pretrained` functions

```python
import fm

# Load ncRNA model (RNA-FM, 640-dim)
model, alphabet = fm.pretrained.rna_fm_t12(
    model_location=None   # None = auto-download; or path to local .pth
)

# Load mRNA model (mRNA-FM, 1280-dim, 3-mer tokenization)
model, alphabet = fm.pretrained.mrna_fm_t12(
    model_location=None
)

# Load from local file
model, alphabet = fm.pretrained.load_model_and_alphabet_local(
    model_location="/path/to/RNA-FM_pretrained.pth",
    theme="rna",          # "rna" for RNA-FM, "rna-3mer" for mRNA-FM
)
```

### Model architecture

| Parameter | RNA-FM | mRNA-FM |
|---|---|---|
| Layers | 12 | 12 |
| Embedding dim | 640 | 1280 |
| FFN hidden dim | 2560 | 5120 |
| Attention heads | 20 | 20 |
| Tokenization | single nucleotide | 3-mer (codon) |
| Training data | 23M ncRNA seqs | 45M mRNA CDS seqs |

---

## `Alphabet` — Tokenization

```python
batch_converter = alphabet.get_batch_converter()

# Tokenize sequences
batch_labels, batch_strs, batch_tokens = batch_converter(sequences)
# sequences: list of (label: str, sequence: str) tuples
# batch_tokens: torch.LongTensor of shape (batch_size, max_seq_len)
```

### Special token indices

```python
alphabet.padding_idx    # <pad> token index
alphabet.cls_idx        # <cls> token index (prepended, position 0)
alphabet.mask_idx       # <mask> token index
alphabet.eos_idx        # <eos> token index (appended, last position)
```

### Valid nucleotide tokens (RNA-FM)

```
A, C, G, U                          # 4 standard RNA bases
R, Y, K, M, S, W, B, D, H, V, N    # IUPAC ambiguity codes
-                                   # gap character
```

### 3-mer tokens (mRNA-FM)

64 codon tokens (AAA, AAC, ..., UUU) plus stop codons (UGA, UAA, UAG).

---

## `model.forward()`

```python
with torch.no_grad():
    results = model(
        tokens,                      # (batch, seq_len) int64 tensor
        repr_layers: list[int] = [], # layers to return: [0, 1, ..., 12]
                                     # 0 = embedding layer (pre-transformer)
                                     # 12 = last transformer layer
        need_head_weights: bool = False,  # return attention weights
        return_contacts: bool = False,    # return contact predictions
    )
```

### `results` dictionary

```python
results["logits"]           # (batch, seq_len, vocab_size) — MLM logits
results["representations"]  # dict: layer_idx → (batch, seq_len, embed_dim)
results["attentions"]       # (batch, layers, heads, seq_len, seq_len) — if need_head_weights
results["contacts"]         # (batch, seq_len, seq_len) — if return_contacts
```

---

## Embedding Extraction Patterns

### Per-token embeddings (for structure prediction, per-residue tasks)

```python
import torch
import fm

model, alphabet = fm.pretrained.rna_fm_t12()
model.eval()
batch_converter = alphabet.get_batch_converter()

sequences = [("seq1", "GGGUGCGAUCAUACC"), ("seq2", "AUGUAAGGCCUUGUA")]
_, _, batch_tokens = batch_converter(sequences)

with torch.no_grad():
    results = model(batch_tokens, repr_layers=[12])

token_embs = results["representations"][12]   # (2, seq_len, 640)

# Strip BOS (pos 0) and EOS (last pos) for per-residue use
for i, seq in enumerate(sequences):
    seq_len = len(seq[1])
    per_residue = token_embs[i, 1:seq_len+1]  # (seq_len, 640)
```

### Mean pooling (sequence-level representation)

```python
def mean_pool(token_embs, batch_tokens, padding_idx):
    """Mean pool over non-padding positions."""
    mask = (batch_tokens != padding_idx).float()        # (batch, seq_len)
    masked = token_embs * mask.unsqueeze(-1)            # (batch, seq_len, dim)
    return masked.sum(dim=1) / mask.sum(dim=1, keepdim=True)  # (batch, dim)

seq_embs = mean_pool(token_embs, batch_tokens, alphabet.padding_idx)
# shape: (batch, 640)
```

### BOS (CLS) token

```python
cls_embs = token_embs[:, 0, :]   # (batch, 640) — position 0 is always <cls>
```

### Multi-layer extraction

```python
with torch.no_grad():
    results = model(batch_tokens, repr_layers=[6, 9, 12])

layer_6  = results["representations"][6]   # (batch, seq_len, 640)
layer_9  = results["representations"][9]
layer_12 = results["representations"][12]
```

### Batch processing for large datasets

```python
from Bio import SeqIO
import numpy as np

def embed_fasta(fasta_path, model, alphabet, layer=12, batch_size=8,
                pooling="mean"):
    """Embed all sequences in a FASTA file."""
    batch_converter = alphabet.get_batch_converter()
    sequences = [(rec.id, str(rec.seq)) for rec in SeqIO.parse(fasta_path, "fasta")]

    all_embs = []
    all_ids  = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i+batch_size]
        labels, _, tokens = batch_converter(batch)
        with torch.no_grad():
            out = model(tokens.to(next(model.parameters()).device),
                        repr_layers=[layer])
        embs = out["representations"][layer]  # (b, L, d)

        if pooling == "mean":
            mask = (tokens != alphabet.padding_idx).float().unsqueeze(-1)
            embs = (embs * mask).sum(1) / mask.sum(1)
        elif pooling == "bos":
            embs = embs[:, 0, :]
        # pooling == "raw": keep as-is (variable length)

        all_embs.append(embs.cpu().numpy())
        all_ids.extend(labels)

    return all_ids, np.concatenate(all_embs, axis=0)
```

---

## Secondary Structure Prediction

Secondary structure is predicted via a ResNet head on top of RNA-FM pairwise embeddings.

### CLI

```bash
python launch/predict.py \
  --config="pretrained/ss_prediction.yml" \
  --data_path="sequences.fasta" \
  --save_dir="results/"
```

### Output format

Results are saved in **CT format** (connectivity table):

```
n_residues   description
1   G   0   2   0   1
2   G   1   3   5   2
...
```

Columns: index, nucleotide, index-1, index+1, pairing-partner (0=unpaired), position.

### Configuration (ss_prediction.yml)

```yaml
classification_threshold: 0.33993712
predictor_name: "pc-resnet_1_sym_first:r-ss"
max_epochs: 50
learning_rate: 0.0001
```

---

## Contact Predictions (Attention-based)

Contact maps can be extracted directly from attention weights:

```python
with torch.no_grad():
    results = model(
        batch_tokens,
        repr_layers=[12],
        need_head_weights=True,
        return_contacts=True,
    )

contacts = results["contacts"]   # (batch, seq_len, seq_len) — symmetric contact map
attentions = results["attentions"]  # (batch, layers, heads, seq_len, seq_len)
```

---

## RNA-FM vs mRNA-FM

| Aspect | RNA-FM | mRNA-FM |
|---|---|---|
| Load function | `fm.pretrained.rna_fm_t12()` | `fm.pretrained.mrna_fm_t12()` |
| `theme` arg | `"rna"` | `"rna-3mer"` |
| Embedding dim | 640 | 1280 |
| Tokenization | single nucleotide | 3-mer / codon |
| Training | 23M ncRNA (RNAcentral) | 45M mRNA CDS |
| Best for | structural RNA, ncRNA, general | coding sequences, codon bias, translation |

For mRNA, use `U` not `T` (RNA convention). The mRNA-FM tokenizer splits sequences into consecutive 3-mers; ensure sequence length is divisible by 3 or handle remainder.

---

## FASTA Input Format

```fasta
>sequence_id optional_description
GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU
>another_rna
AUGUAAGGCCUUGUAACGCUCUAAACUUCCCCCGCGACGUUUUU
```

- Use RNA alphabet: `A`, `C`, `G`, `U` (not `T`)
- Max length: 1024 nucleotides
- IUPAC ambiguity codes supported (`N`, `R`, `Y`, etc.)

---

## Downstream Task Examples

### FASTA similarity search with FAISS

```python
import faiss
import numpy as np

ids, embs = embed_fasta("sequences.fasta", model, alphabet)
embs = embs.astype(np.float32)
faiss.normalize_L2(embs)

index = faiss.IndexFlatIP(embs.shape[1])
index.add(embs)

# Query
query_ids, query_embs = embed_fasta("query.fasta", model, alphabet)
query_embs = query_embs.astype(np.float32)
faiss.normalize_L2(query_embs)

k = 5
distances, neighbors = index.search(query_embs, k)
for q, (dists, nbrs) in zip(query_ids, zip(distances, neighbors)):
    print(f"Query {q}: top-{k} = {[ids[n] for n in nbrs]}")
```

### RNA family classification

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Embed labeled sequences
ids, X = embed_fasta("labeled.fasta", model, alphabet)
y = [label_map[seq_id] for seq_id in ids]  # integer class labels

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
print(f"Accuracy: {clf.score(X_test, y_test):.3f}")
```

---

## Related Models in the ml4bio RNA Ecosystem

| Model | Task | Input | Output |
|---|---|---|---|
| **RhoFold+** | 3D structure prediction | FASTA / MSA | PDB + confidence |
| **RhoDesign** | Inverse folding | PDB structure | Sequences |
| **RiboDiffusion** | Diffusion inverse folding | PDB structure | FASTA (diverse) |
| **e2efold** | Secondary structure | FASTA | CT contact table |

All use RNA-FM embeddings as input features or as the backbone encoder.
