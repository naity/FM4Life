# ESM3 API Reference

> Adapted from K-Dense-AI/claude-scientific-skills (MIT License).
> Enhanced with additional parameter guidance, embedding extraction, and error handling patterns.

## Model Overview

| Model | Params | Access | Notes |
|---|---|---|---|
| `esm3-sm-open-v1` | 1.4B | Local | Open weights; fine-tunable |
| `esm3-medium-2024-08` | 7B | Forge API | Best production quality/speed |
| `esm3-large-2024-03` | 98B | Forge API | Highest accuracy |
| `esm3-medium-multimer-2024-09` | 7B | Forge API | Protein complexes (experimental) |

## ESMProtein — Full Field Reference

```python
from esm.sdk.api import ESMProtein, FunctionAnnotation

protein = ESMProtein(
    sequence="MPRT____KEND",          # str; use '_' for masked positions
    coordinates=coords,               # np.ndarray (L, 37, 3) or None
    secondary_structure="HHHCCC",     # str of H/E/C, length L, or None
    function_annotations=[            # list[FunctionAnnotation] or None
        FunctionAnnotation(label="kinase", start=10, end=80),
    ],
    sasa=sasa_array,                  # np.ndarray (L,) float, or None
)
```

### Masking conventions

| Input | Meaning |
|---|---|
| `"_"` at a position | Generate this residue |
| Any standard amino acid | Fixed constraint — not changed during generation |
| `sequence=None` | Fully masked sequence track (used in inverse folding) |
| `"_" * L` | Generate entire sequence from scratch |

### FunctionAnnotation

```python
from esm.sdk.api import FunctionAnnotation

FunctionAnnotation(
    label="fluorescent_protein",  # functional label string
    start=50,                     # 1-indexed start residue (inclusive)
    end=150,                      # 1-indexed end residue (inclusive)
)
```

Labels come from the InterPro/GO vocabulary used during ESM3 training. Use descriptive biological function terms.

## GenerationConfig — Full Parameter Reference

```python
from esm.sdk.api import GenerationConfig

config = GenerationConfig(
    track="sequence",              # Required: "sequence", "structure", or "function"
    num_steps=16,                  # Demasking iterations
    temperature=0.7,               # Sampling temperature
    top_p=None,                    # Nucleus sampling threshold (optional)
    condition_on_coordinates_only=False,  # For inverse folding
)
```

### num_steps guidance

| Scenario | Suggested num_steps |
|---|---|
| Fill a short gap (< 20 residues) | `n_masked` |
| Fill a medium gap (20–100 residues) | `n_masked // 2` |
| Generate full sequence from scratch | `len(sequence) // 2` |
| Maximum quality (slow) | `n_masked` |
| Fast prototyping | 8–16 |

More steps = more demasking iterations = generally higher quality but linear increase in compute.

### temperature guidance

| Temperature | Effect | Use when |
|---|---|---|
| 0.0 | Deterministic (greedy) | Reproducible benchmarks |
| 0.3–0.5 | Conservative, high confidence | Optimizing known scaffold |
| 0.6–0.8 | Balanced exploration | General design |
| 0.9–1.0 | High diversity | Exploring novel sequences |

## Loading Models

### Local (esm3-sm-open-v1 only)

```python
import torch
from esm.models.esm3 import ESM3

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ESM3.from_pretrained("esm3-sm-open-v1").to(device)
model.eval()  # disable dropout for deterministic inference
```

### Forge API

```python
from esm.sdk.forge import ESM3ForgeInferenceClient

model = ESM3ForgeInferenceClient(
    model="esm3-medium-2024-08",           # or "esm3-large-2024-03"
    url="https://forge.evolutionaryscale.ai",
    token="<your-forge-token>",
)
```

Get a Forge token at https://forge.evolutionaryscale.ai.

## Advanced Generation Patterns

### Constrained design — fix active site residues

```python
def mask_except(sequence, fixed_positions):
    """Mask all positions except the specified ones (0-indexed)."""
    chars = ["_"] * len(sequence)
    for pos in fixed_positions:
        chars[pos] = sequence[pos]
    return "".join(chars)

original = "MPRTKEINDAGLIVHSPQWFYK"
active_site = [4, 5, 6, 15, 16]  # 0-indexed positions to preserve

protein = ESMProtein(sequence=mask_except(original, active_site))
result = model.generate(protein, GenerationConfig(track="sequence", num_steps=30, temperature=0.7))
```

### Secondary structure conditioning

Use known secondary structure elements to guide sequence design:

```python
protein = ESMProtein(
    sequence="_" * 60,
    secondary_structure="C" * 5 + "H" * 20 + "C" * 5 + "E" * 10 + "C" * 20,
)
result = model.generate(protein, GenerationConfig(track="sequence", num_steps=30, temperature=0.6))
```

### Variant generation — sample multiple designs

```python
import numpy as np

def generate_variants(model, base_sequence, n_variants=10, n_mask=5, temperature=0.8):
    """Generate variants by masking random positions and re-generating."""
    results = []
    for _ in range(n_variants):
        positions = np.random.choice(len(base_sequence), size=n_mask, replace=False)
        seq_list = list(base_sequence)
        for pos in positions:
            seq_list[pos] = "_"
        protein = ESMProtein(sequence="".join(seq_list))
        result = model.generate(
            protein,
            GenerationConfig(track="sequence", num_steps=n_mask, temperature=temperature),
        )
        results.append(result.sequence)
    return results
```

### Temperature annealing

Start diverse, refine toward a consensus:

```python
protein = ESMProtein(sequence="_" * 100)

for temperature in [1.0, 0.8, 0.6, 0.4]:
    protein = model.generate(
        protein,
        GenerationConfig(track="sequence", num_steps=15, temperature=temperature),
    )
```

## Extracting Embeddings from ESM3

ESM3 also produces sequence representations via its forward pass:

```python
import torch

protein = ESMProtein(sequence="MPRTKEINDAGLIVHSP")
protein_tensor = model.encode(protein)

with torch.no_grad():
    output = model.forward(protein_tensor)

# output.embeddings: (1, seq_len, hidden_dim)
per_residue  = output.embeddings[0]          # (L, hidden_dim)
per_sequence = per_residue.mean(dim=0)       # (hidden_dim,)
```

Note: for dedicated embedding tasks, ESM-C is more efficient (see `skills/esmc/`).

## Forge Async Batch Processing

For high-throughput workflows with Forge:

```python
import asyncio
from esm.sdk.forge import ESM3ForgeInferenceClient
from esm.sdk.api import ESMProtein, GenerationConfig

client = ESM3ForgeInferenceClient(model="esm3-medium-2024-08", token="<token>")

async def batch_generate(sequences, config):
    proteins = [ESMProtein(sequence=seq) for seq in sequences]
    tasks = [client.async_generate(p, config) for p in proteins]
    return await asyncio.gather(*tasks)

sequences = ["MPRT" + "_" * 40 + "KEND"] * 20
config = GenerationConfig(track="sequence", num_steps=20, temperature=0.7)
results = asyncio.run(batch_generate(sequences, config))
```

## Error Handling

```python
try:
    result = model.generate(protein, config)
except ValueError as e:
    # Invalid sequence characters or incompatible modality inputs
    print(f"Input error: {e}")
except RuntimeError as e:
    # Model inference failure
    print(f"Generation error: {e}")
except torch.cuda.OutOfMemoryError:
    # Reduce sequence length or use CPU
    print("GPU OOM — try a shorter sequence or esm3-sm-open-v1 on CPU")
    model = model.to("cpu")
    result = model.generate(protein, config)
```

## Citation

```
Hayes, T. et al. (2025). Simulating 500 million years of evolution with a language model.
Science. https://doi.org/10.1126/science.ads0018
```
