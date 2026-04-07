# ProtT5 API Reference

## Preprocessing — Required for All ProtTrans Models

Unlike ESM2 or ESM-C, ProtTrans models require explicit preprocessing:

```python
import re

def preprocess_sequence(sequence: str) -> str:
    """
    Prepare a protein sequence for ProtTrans tokenization.
    - Replace rare/ambiguous amino acids (U, Z, O, B) with X
    - Add a space between every amino acid character
    """
    return " ".join(list(re.sub(r"[UZOB]", "X", sequence.upper())))

# Single sequence
s = preprocess_sequence("MKTAYIAKQRQISFVK")
# → "M K T A Y I A K Q R Q I S F V K"

# Batch
sequences = ["MKTAYIAKQR", "AGLIVHSP"]
processed = [preprocess_sequence(s) for s in sequences]
```

**Why this matters:** ProtT5 was pre-trained with space-separated single amino acid tokens. Feeding un-spaced sequences causes the tokenizer to produce wrong tokens (subword pieces instead of single AAs), silently producing incorrect embeddings.

## Model Loading

### Recommended: encoder-only, half-precision (fast, low memory)

```python
import torch
from transformers import T5Tokenizer, T5EncoderModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = T5Tokenizer.from_pretrained(
    "Rostlab/prot_t5_xl_half_uniref50-enc",
    do_lower_case=False,
)
model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_half_uniref50-enc").to(device)
if device.type == "cpu":
    model = model.float()  # half-precision not supported on CPU
model.eval()
```

### Full T5 model (encoder + decoder, needed for generative tasks)

```python
from transformers import T5Tokenizer, T5ForConditionalGeneration

tokenizer = T5Tokenizer.from_pretrained("Rostlab/prot_t5_xl_uniref50", do_lower_case=False)
model = T5ForConditionalGeneration.from_pretrained("Rostlab/prot_t5_xl_uniref50").to(device)
```

### ProtBERT (lighter, lower quality)

```python
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert_bfd", do_lower_case=False)
model = BertModel.from_pretrained("Rostlab/prot_bert_bfd").to(device)
model.eval()
```

## Output Shape and Special Token Handling

ProtT5 (T5 encoder) and ProtBERT (BERT encoder) differ in their output structure:

### ProtT5 encoder output

```
Input IDs: [aa1, aa2, ..., aaL, EOS]    → length L+1
Output:    (batch, L+1, 1024)
Residues:  output[0, :L]                 → (L, 1024)
```

No leading [CLS] — T5 encoder does not prepend a classification token. The trailing EOS is removed by slicing `[:seq_len]`.

```python
# Single sequence
seq_len = len(original_sequence)
per_residue = output.last_hidden_state[0, :seq_len]   # (L, 1024)
per_protein  = per_residue.mean(dim=0)                 # (1024,)
```

### ProtBERT output (BERT encoder)

```
Input IDs: [CLS, aa1, aa2, ..., aaL, SEP]    → length L+2
Output:    (batch, L+2, 1024)
Residues:  output[0, 1:-1]                     → (L, 1024)
Pool:      output.pooler_output                → (1024,) — [CLS] representation
```

```python
# ProtBERT
per_residue = output.last_hidden_state[0, 1:-1]  # strip [CLS] and [SEP]
per_protein  = per_residue.mean(dim=0)
# OR use the pooler (trained [CLS] embedding — often slightly better for classification)
cls_embedding = output.pooler_output[0]           # (1024,)
```

## Batch Processing with Padding

```python
import re, torch
import torch.nn.functional as F

def batch_embed(model, tokenizer, sequences, device, batch_size=8):
    """Batch embed sequences, return mean-pooled (N, 1024) tensor."""
    processed = [" ".join(list(re.sub(r"[UZOB]", "X", s))) for s in sequences]
    lengths = [len(s) for s in sequences]
    all_embeddings = []

    for i in range(0, len(processed), batch_size):
        batch_seqs = processed[i : i + batch_size]
        batch_lens = lengths[i : i + batch_size]

        ids = tokenizer(
            batch_seqs,
            return_tensors="pt",
            padding="longest",
            add_special_tokens=True,
        ).to(device)

        with torch.no_grad():
            output = model(**ids)

        for j, seq_len in enumerate(batch_lens):
            per_residue = output.last_hidden_state[j, :seq_len].float()
            all_embeddings.append(per_residue.mean(dim=0).cpu())

        if (i // batch_size) % 10 == 0:
            print(f"  {min(i + batch_size, len(sequences))}/{len(sequences)}", flush=True)

    return torch.stack(all_embeddings)  # (N, 1024)
```

## Extracting Specific Layers

ProtT5-XL has 24 transformer layers. The last layer is the default; earlier layers can be useful for different tasks:

```python
output = model(**ids, output_hidden_states=True)

# output.hidden_states: tuple of (batch, L+1, 1024) for each layer
# Index 0 = embedding layer, 1..24 = transformer layers
layer_12 = output.hidden_states[12][0, :seq_len]  # middle layer
layer_24 = output.hidden_states[24][0, :seq_len]  # last (same as last_hidden_state)
```

For most tasks, the last layer works well. For evolutionary/functional tasks, middle layers (12–18) are sometimes better.

## Downstream Tasks

### Sequence classification with sklearn

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Get embeddings
X_train = batch_embed(model, tokenizer, train_sequences, device).numpy()
X_test  = batch_embed(model, tokenizer, test_sequences,  device).numpy()

# Optional: standardize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

clf = LogisticRegression(max_iter=1000, C=1.0)
clf.fit(X_train, train_labels)
print(f"Accuracy: {clf.score(X_test, test_labels):.3f}")
```

### Fine-tuning with HuggingFace Trainer

ProtT5 can be fine-tuned end-to-end. For sequence classification:

```python
from transformers import T5EncoderModel, T5Tokenizer
import torch.nn as nn

class ProteinClassifier(nn.Module):
    def __init__(self, model_name, num_labels, dropout=0.1):
        super().__init__()
        self.encoder = T5EncoderModel.from_pretrained(model_name)
        hidden = self.encoder.config.d_model  # 1024 for XL
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )

    def forward(self, input_ids, attention_mask, labels=None, seq_lengths=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pool (masking out EOS and padding)
        mask = attention_mask.unsqueeze(-1).float()
        summed = (out.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1)
        pooled = summed / counts

        logits = self.head(pooled)
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
            return loss, logits
        return logits
```

### Using pre-trained fine-tuned checkpoints

Rostlab publishes ready-to-use fine-tuned models:

```python
from transformers import pipeline, BertTokenizer, BertForTokenClassification

# Secondary structure (3-class: helix/sheet/coil)
tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert_bfd_ss3", do_lower_case=False)
model = BertForTokenClassification.from_pretrained("Rostlab/prot_bert_bfd_ss3")

sequence = "M K T A Y I A K Q R Q I S F V K"  # space-separated
inputs = tokenizer(sequence, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits[0, 1:-1]  # strip [CLS] and [SEP]
ss3_labels = logits.argmax(dim=-1)  # 0=helix, 1=sheet, 2=coil (check label mapping)
```

```python
from transformers import pipeline, BertForSequenceClassification, BertTokenizer

# Membrane prediction (binary)
tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert_bfd_membrane", do_lower_case=False)
model = BertForSequenceClassification.from_pretrained("Rostlab/prot_bert_bfd_membrane")
```

### FAISS similarity search

```python
import faiss, numpy as np
import torch.nn.functional as F

embeddings = batch_embed(model, tokenizer, db_sequences, device)  # (N, 1024)
embeddings_norm = F.normalize(embeddings, dim=-1).numpy().astype("float32")

d = embeddings_norm.shape[1]
index = faiss.IndexFlatIP(d)  # cosine similarity via inner product
index.add(embeddings_norm)

# Query
query_emb = F.normalize(batch_embed(model, tokenizer, [query_seq], device), dim=-1)
query_np = query_emb.numpy().astype("float32")
distances, indices = index.search(query_np, k=10)
```

## Saving / Loading Embeddings

```python
import numpy as np, h5py

embeddings = batch_embed(model, tokenizer, sequences, device)

# NumPy
np.save("prott5_embeddings.npy", embeddings.numpy())
loaded = torch.from_numpy(np.load("prott5_embeddings.npy"))

# HDF5 (one dataset per sequence)
with h5py.File("prott5_embeddings.h5", "w") as f:
    for seq_id, emb in zip(seq_ids, embeddings):
        f.create_dataset(seq_id, data=emb.numpy())
```

## Memory and Performance Notes

- `prot_t5_xl_half_uniref50-enc` uses ~4GB GPU memory in half-precision
- Full `prot_t5_xl_uniref50` uses ~12GB (includes decoder weights)
- ProtBERT-BFD uses ~1.7GB
- For CPU: always convert to float32: `model.float()`; expect ~10–50× slower than GPU
- Max sequence length: 1022 residues before special tokens

## Citation

```
Elnaggar, A. et al. (2021). ProtTrans: Toward understanding the language of life
through self-supervised learning. IEEE TPAMI.
https://doi.org/10.1109/TPAMI.2021.3095381
```
