# scGPT API Reference

---

## Installation

```bash
pip install scgpt "flash-attn<1.0.5"
```

Pin flash-attn below 1.0.5 for compatibility. If issues arise:
```bash
pip install scgpt "flash-attn<1.0.5" "orbax<0.1.8"
```

---

## Core Classes

### `TransformerModel` — `scgpt.model.model`

Main model class for embedding and classification.

```python
from scgpt.model import TransformerModel

model = TransformerModel(
    ntokens: int,          # vocabulary size (len(vocab))
    embsize: int,          # embedding dimension (e.g., 512)
    nhead: int,            # attention heads (e.g., 8)
    d_hid: int,            # feedforward hidden dim (e.g., 512)
    nlayers: int,          # transformer layers (e.g., 12)
    vocab: GeneVocab,      # gene vocabulary
    dropout: float = 0.2,
    pad_token: str = "<pad>",
    pad_value: int = 0,
    do_mvc: bool = False,  # masked value completion objective
    do_dab: bool = False,  # domain adversarial batch correction
    use_batch_labels: bool = False,
    num_batch_labels: int = 0,
    domain_spec_batchnorm: bool = False,
    n_input_bins: int = 0,
    ecs_threshold: float = 0.3,
    explicit_zero_prob: bool = False,
    use_mod: bool = False,  # multi-omics modality tokens
    pre_norm: bool = False,
)
```

#### Key methods

```python
# Forward pass
output = model.forward(
    gene_ids,                    # (batch, seq_len) int tensor
    values,                      # (batch, seq_len) float tensor — binned expression
    src_key_padding_mask=None,   # (batch, seq_len) bool tensor — True = padded
    CLS: bool = False,           # include CLS classification head
    MVC: bool = False,           # masked value completion head
    ECS: bool = False,           # elastic cell similarity
    batch_labels=None,           # (batch,) batch IDs for DSBN
)
# Returns dict with keys: 'cell_emb', 'cls_output', 'mvc_output', etc.

# Batch embedding (recommended for inference)
embeddings = model.encode_batch(
    all_gene_ids,                # (n_cells, seq_len)
    all_values,                  # (n_cells, seq_len)
    src_key_padding_mask=None,
    batch_size: int = 64,
    batch_labels=None,
    output_to_cpu: bool = True,
    time_step: int = 0,
    return_np: bool = True,      # return numpy array vs tensor
)
# Returns: (n_cells, embsize) array/tensor
```

---

### `Preprocessor` — `scgpt.preprocess`

Standardized preprocessing pipeline.

```python
from scgpt.preprocess import Preprocessor

preprocessor = Preprocessor(
    use_key: str = "X",               # adata layer to use
    filter_gene_by_counts: int = 3,   # min counts to keep gene
    filter_cell_by_counts: int = False,
    normalize_total: float = 10000,   # depth normalization target
    log1p: bool = True,               # log(x+1) transform
    subset_hvg: int = 1200,           # n_top_genes (highly variable)
    hvg_use_key: str = None,
    binning: int = 51,                # expression quantization bins
    result_binned_key: str = "X_binned",
)

# Execute pipeline
preprocessor(adata, batch_key=None)
# adata.layers["X_binned"] now contains quantized expression
```

---

### `GeneVocab` — `scgpt.tokenizer.gene_tokenizer`

Maps gene names to integer IDs.

```python
from scgpt.tokenizer.gene_tokenizer import GeneVocab

# Load from checkpoint
vocab = GeneVocab.from_file(model_dir / "vocab.json")

# Vocabulary size
print(len(vocab))  # ~60,697 genes

# Token lookup
gene_id = vocab["TP53"]
gene_name = vocab.id2token[gene_id]

# Special tokens
pad_id = vocab[vocab.pad_token]   # <pad>
cls_id = vocab["<cls>"]
eoc_id = vocab["<eoc>"]
```

---

### `GeneEmbedding` — `scgpt.tasks.grn`

Gene-level embeddings for regulatory network analysis.

```python
from scgpt.tasks.grn import GeneEmbedding

# gene_embeddings: dict {gene_name: embedding_vector}
gene_emb = GeneEmbedding(gene_embeddings)

# Find similar genes
similar_genes = gene_emb.get_similar_genes(
    "TP53",
    subset=hvg_gene_list,    # optional: restrict search space
)

# Compute similarity scores
scores = gene_emb.compute_similarities("MYC", subset=None)

# Build network graph (returns networkx Graph)
network = gene_emb.generate_network(threshold=0.5)

# Score gene sets (metagenes)
gene_emb.score_metagenes(adata, metagenes={"pathway1": ["GENE1", "GENE2"]})

# Visualize
gene_emb.plot_similarities("TP53", n_genes=10)
```

---

## Task Functions

### Cell Embedding — `scgpt.tasks.cell_emb`

```python
from scgpt.tasks.cell_emb import get_batch_cell_embeddings

embeddings = get_batch_cell_embeddings(
    adata,
    cell_embedding_mode: str = "cls",  # "cls", "avg-pool", "w-pool"
    model,
    vocab,
    max_length: int = 1200,
    batch_size: int = 64,
    model_configs: dict = None,
    gene_ids: np.ndarray = None,
    use_batch_labels: bool = False,
)
# Returns: (n_cells, embsize) numpy array
```

Convenience wrapper for loading from file:
```python
from scgpt.tasks.cell_emb import embed_data

embeddings = embed_data(
    adata_or_file,           # AnnData or path to h5ad
    model_dir,
    gene_col="feature_name", # column in adata.var with gene names
    max_length=1200,
    batch_size=64,
    device="cuda",
    use_fast_transformer=True,
    return_new_adata=True,   # return AnnData with embeddings
)
```

### Utility — `scgpt.utils.util`

```python
from scgpt.utils.util import load_pretrained, set_seed

# Load weights with size mismatch handling
load_pretrained(model, model_dir, verbose=False)

# Reproducibility
set_seed(42)
```

---

## Tokenization

```python
from scgpt.tokenizer import tokenize_and_pad_batch

tokenized = tokenize_and_pad_batch(
    data,              # (n_cells, n_genes) binned expression array
    gene_ids,          # (n_genes,) integer gene IDs
    max_len: int,      # pad/truncate to this length
    vocab,
    pad_token="<pad>",
    pad_value=0,
    append_cls=True,   # prepend <cls> token
    include_zero_gene=True,  # include unexpressed genes
)
# Returns dict: {"genes": (n, max_len), "values": (n, max_len)}
```

---

## Preprocessing Pipeline Details

```python
import scanpy as sc
from scgpt.preprocess import Preprocessor

# 1. Load data
adata = sc.read_h5ad("data.h5ad")

# 2. Map gene names to vocab (filter to genes in vocabulary)
vocab = GeneVocab.from_file(model_dir / "vocab.json")
adata.var["id_in_vocab"] = [
    1 if gene in vocab else -1 for gene in adata.var_names
]
adata = adata[:, adata.var["id_in_vocab"] >= 0]

# 3. Preprocess
preprocessor = Preprocessor(n_top_genes=1200, binning=51)
preprocessor(adata, batch_key=None)

# 4. Get gene IDs
gene_ids = np.array([vocab[g] for g in adata.var_names], dtype=int)

# 5. Get expression matrix
all_counts = adata.layers["X_binned"].toarray()  # (n_cells, n_genes)
```

---

## Multi-Omics (CITE-seq)

```python
# Separate modalities
rna_adata = adata[:, adata.var["feature_types"] == "Gene Expression"]
adt_adata = adata[:, adata.var["feature_types"] == "Antibody Capture"]

# Preprocess each separately
preprocessor_rna = Preprocessor(n_top_genes=1200, binning=51)
preprocessor_adt = Preprocessor(n_top_genes=None, binning=51)
preprocessor_rna(rna_adata)
preprocessor_adt(adt_adata)

# Concatenate
combined = np.concatenate([
    rna_adata.layers["X_binned"],
    adt_adata.layers["X_binned"]
], axis=1)

# Enable modality tracking in model
model = TransformerModel(..., use_mod=True)
```

---

## Reference Mapping with FAISS

For mapping query cells onto a large reference atlas:

```python
import faiss
import numpy as np

# Build index from reference embeddings (one-time)
ref_embs = adata_ref.obsm["X_scGPT"].astype(np.float32)
faiss.normalize_L2(ref_embs)

index = faiss.IndexFlatIP(ref_embs.shape[1])  # inner product = cosine after L2 norm
index.add(ref_embs)

# Search: find k nearest reference cells for each query cell
query_embs = adata_query.obsm["X_scGPT"].astype(np.float32)
faiss.normalize_L2(query_embs)

k = 10
distances, indices = index.search(query_embs, k)

# Transfer labels by majority vote
ref_labels = adata_ref.obs["cell_type"].values
predicted = []
for idx_row in indices:
    votes = ref_labels[idx_row]
    predicted.append(pd.Series(votes).mode()[0])

adata_query.obs["predicted_cell_type"] = predicted
```

---

## Multi-Batch Integration

```python
import scanpy as sc

# Combine batches, add batch column
adata = sc.concat([adata1, adata2, adata3], label="batch_id")
adata.obs["batch"] = adata.obs["batch_id"].astype("category")

# Preprocess combined
preprocessor(adata, batch_key="batch")

# Encode with batch correction (DSBN)
# (requires model loaded with use_batch_labels=True, num_batch_labels=n_batches)
batch_ids = adata.obs["batch"].cat.codes.values
cell_embeddings = model.encode_batch(
    all_gene_ids,
    all_values.float(),
    batch_labels=torch.from_numpy(batch_ids).long(),
    batch_size=64,
    return_np=True,
)
adata.obsm["X_scGPT"] = cell_embeddings

# Evaluate integration quality
from scgpt.utils.util import eval_scib_metrics
scib_scores = eval_scib_metrics(adata, batch_key="batch", label_key="cell_type")
```

---

## Perturbation Prediction

```python
from scgpt.model.generation_model import TransformerGenerator

# Load generator model (trained for perturbation)
# Uses GEARS (Gene Expression And Regulatory Signatures) framework
generator = TransformerGenerator(
    ntokens=len(vocab),
    embsize=512,
    nhead=8,
    d_hid=512,
    nlayers=12,
    vocab=vocab,
)
generator.load_state_dict(torch.load(model_dir / "best_model.pt"))

# Predict single and double perturbations
perturbations = [
    ["GENE_A"],           # single knockout
    ["GENE_A", "GENE_B"], # double knockout
]
predictions = generator.pred_perturb(
    batch_data,
    pert_list=perturbations,
)
# predictions: (n_perturbations, n_genes) predicted expression
```

---

## Output Conventions

| Output | Location | Shape | Description |
|---|---|---|---|
| Cell embeddings | `adata.obsm["X_scGPT"]` | `(n_cells, embsize)` | Primary representation |
| Cell type predictions | `adata.obs["predicted_cell_type"]` | `(n_cells,)` | After annotation |
| Cluster labels | `adata.obs["leiden"]` | `(n_cells,)` | After clustering on embeddings |
| UMAP coordinates | `adata.obsm["X_umap"]` | `(n_cells, 2)` | After `sc.tl.umap` |

---

## Tutorials

All in `tutorials/` in the scGPT repository:

| Tutorial | Task |
|---|---|
| `Tutorial_Annotation.ipynb` | Cell type annotation with fine-tuning |
| `Tutorial_Perturbation.ipynb` | Perturbation response prediction |
| `Tutorial_Integration.ipynb` | Multi-batch integration |
| `Tutorial_Reference_Mapping.ipynb` | Reference mapping with label transfer |
| `Tutorial_GRN.ipynb` | Gene regulatory network inference |
| `Tutorial_Multiomics.ipynb` | CITE-seq multi-omics integration |
| `Tutorial_ZeroShot_Integration.ipynb` | Zero-shot integration |
