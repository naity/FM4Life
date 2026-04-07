# ESM2 Embeddings — Reference

## Batch Processing

Processing sequences one at a time is slow. Use HuggingFace's tokenizer padding to batch efficiently.

```python
from transformers import EsmTokenizer, EsmModel
import torch

model_name = "facebook/esm2_t33_650M_UR50D"
tokenizer = EsmTokenizer.from_pretrained(model_name)
model = EsmModel.from_pretrained(model_name).eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

sequences = [
    "MKTAYIAKQRQISFVK",
    "AGLIVHSPQKTEFLND",
    "MPRTKEINDAGLIVHSP",
]

def get_embeddings(sequences, batch_size=8):
    all_embeddings = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,       # pad shorter sequences
            truncation=True,    # truncate at max_length
            max_length=1024,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        # outputs.last_hidden_state: (batch, max_len+2, hidden_dim)
        # attention_mask marks real tokens (1) vs padding (0)
        hidden = outputs.last_hidden_state  # includes [CLS] and [EOS]
        mask = inputs["attention_mask"]     # (batch, max_len+2)

        for j in range(len(batch)):
            # Get true sequence length (excluding [CLS], [EOS], padding)
            seq_len = mask[j].sum().item() - 2
            # Slice per-residue: [1 : seq_len+1]
            per_residue = hidden[j, 1:seq_len + 1]   # (L, hidden_dim)
            per_sequence = per_residue.mean(dim=0)    # (hidden_dim,)
            all_embeddings.append(per_sequence.cpu())

    return torch.stack(all_embeddings)  # (N, hidden_dim)

embeddings = get_embeddings(sequences)
print(embeddings.shape)  # (3, 1280)
```

## Layer Selection

ESM2 has multiple transformer layers. The final layer is not always best:

| Task | Recommended layer |
|---|---|
| Structure (contact prediction, folding) | Last layer (e.g., 33 for 650M) |
| Evolutionary/functional similarity | Middle layers (~layer 20-25 for 650M) |
| General purpose | Last layer is a safe default |

To extract a specific layer:

```python
inputs = tokenizer(sequence, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)

# outputs.hidden_states: tuple of (batch, L+2, hidden_dim) for each layer
# Index 0 = embedding layer, 1..N = transformer layers
layer_20 = outputs.hidden_states[20][0, 1:-1]  # per-residue, layer 20
```

## Normalization

Always L2-normalize before computing cosine similarity:

```python
import torch.nn.functional as F

normalized = F.normalize(embeddings, dim=-1)  # (N, hidden_dim)
similarity_matrix = normalized @ normalized.T  # (N, N) cosine similarities
```

For clustering (k-means, UMAP), normalization is optional but helps when distances matter.

## Memory-Efficient Inference

For large datasets or limited GPU memory:

```python
# Half precision reduces memory by ~2x with minimal accuracy loss
model = EsmModel.from_pretrained(model_name, torch_dtype=torch.float16).eval().to(device)

# Or use BitsAndBytes 8-bit quantization for very large models
from transformers import BitsAndBytesConfig
quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = EsmModel.from_pretrained(model_name, quantization_config=quantization_config)
```

## Saving and Loading Embeddings

```python
import numpy as np

# Save
np.save("embeddings.npy", embeddings.numpy())

# Load
embeddings = torch.from_numpy(np.load("embeddings.npy"))
```

For large datasets, use HDF5:
```python
import h5py

with h5py.File("embeddings.h5", "w") as f:
    for i, (seq_id, emb) in enumerate(zip(seq_ids, embeddings)):
        f.create_dataset(seq_id, data=emb.numpy())
```

## Downstream Tasks

**Sequence classification (e.g., subcellular localization, family)**

Option A — use embeddings as features for sklearn (no fine-tuning):
```python
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression(max_iter=1000)
clf.fit(train_embeddings.numpy(), train_labels)
preds = clf.predict(test_embeddings.numpy())
```

Option B — fine-tune ESM2 end-to-end with HuggingFace's built-in classification head:
```python
from transformers import EsmForSequenceClassification, EsmTokenizer
import torch

model = EsmForSequenceClassification.from_pretrained(
    "facebook/esm2_t33_650M_UR50D",
    num_labels=2,  # adjust for your task
)
# Then use Trainer or a training loop — model outputs logits directly
```

**Regression (e.g., fitness, stability, Tm)**
Same setup, swap classifier for regressor:

```python
from sklearn.ensemble import GradientBoostingRegressor

reg = GradientBoostingRegressor()
reg.fit(train_embeddings.numpy(), train_values)
```

**Sequence similarity search**
Use FAISS for fast approximate nearest neighbors over large embedding sets:

```python
import faiss

d = embeddings.shape[1]
index = faiss.IndexFlatIP(d)  # inner product (cosine if normalized)
index.add(F.normalize(embeddings, dim=-1).numpy())

query = F.normalize(query_embedding.unsqueeze(0), dim=-1).numpy()
distances, indices = index.search(query, k=10)  # top-10 nearest
```
