# ProstT5 API Reference

## Overview

ProstT5 is a T5 model finetuned from ProtT5-XL-U50 on 17 million AlphaFoldDB proteins annotated with Foldseek 3Di structural tokens. It is both a sequence encoder (for embeddings) and a sequence-to-sequence translator (for AA↔3Di conversion).

## 3Di Structural Alphabet

3Di is a 20-letter structural alphabet developed by Foldseek. Each residue in a protein is assigned one of 20 structural tokens based on the geometry of its local neighborhood. The tokens are single lowercase letters (`a`-`t` approximately).

**Properties:**
- One token per residue, same length as the AA sequence
- Captures local structural context (secondary structure, geometry)
- Directly usable as input to Foldseek for fast structure search
- Encodes structure without 3D coordinates

## Model Loading

### For embeddings only (fast, encoder-only)

```python
import torch
from transformers import T5Tokenizer, T5EncoderModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = T5Tokenizer.from_pretrained("Rostlab/ProstT5", do_lower_case=False)
model = T5EncoderModel.from_pretrained("Rostlab/ProstT5").to(device)
model.half() if device.type == "cuda" else model.float()
model.eval()
```

### For translation (encoder + decoder required)

```python
from transformers import T5Tokenizer, AutoModelForSeq2SeqLM

tokenizer = T5Tokenizer.from_pretrained("Rostlab/ProstT5", do_lower_case=False)
model = AutoModelForSeq2SeqLM.from_pretrained("Rostlab/ProstT5").to(device)
model.half() if device.type == "cuda" else model.float()
model.eval()
```

The half-precision variant `Rostlab/ProstT5_fp16` is already stored in fp16 and loads faster on GPU.

## Preprocessing — Detailed Rules

```python
import re

# Amino acid sequence: UPPERCASE, spaces between each AA, replace UZOB→X, prepend <AA2fold>
def preprocess_aa(sequence: str) -> str:
    seq = re.sub(r"[UZOB]", "X", sequence.upper())
    return "<AA2fold> " + " ".join(list(seq))

# 3Di sequence: lowercase (already), spaces between each token, prepend <fold2AA>
def preprocess_3di(structure: str) -> str:
    return "<fold2AA> " + " ".join(list(structure.lower()))

# Mixed batch (detect by case)
def preprocess_auto(sequence: str) -> str:
    if sequence.isupper() or any(c.isupper() for c in sequence):
        return preprocess_aa(sequence)
    else:
        return preprocess_3di(sequence)
```

**Why lowercase for 3Di:** ProstT5 uses lowercase letters for 3Di tokens to avoid clashing with the uppercase amino acid vocabulary in the shared tokenizer. If you feed lowercase sequences without `<fold2AA>`, or uppercase without `<AA2fold>`, the model may produce garbage outputs.

## Embedding Shapes

For a sequence of length L:

| Input type | Input IDs length | Output shape | Residue slice |
|---|---|---|---|
| AA with `<AA2fold>` prefix | L + 2 (prefix + AA + EOS) | (1, L+2, 1024) | `[1 : L+1]` |
| 3Di with `<fold2AA>` prefix | L + 2 | (1, L+2, 1024) | `[1 : L+1]` |
| ProtT5 (no prefix) | L + 1 (AA + EOS) | (1, L+1, 1024) | `[0 : L]` |

Always skip index 0 (prefix token) and stop before the EOS token.

## Batch Embedding

```python
import re, torch
import torch.nn.functional as F

def embed_sequences(model, tokenizer, sequences, device, is_aa=True):
    """Embed a list of sequences (AA or 3Di). Returns (N, 1024) tensor."""
    if is_aa:
        processed = [preprocess_aa(s) for s in sequences]
    else:
        processed = [preprocess_3di(s) for s in sequences]
    lengths = [len(s) for s in sequences]

    ids = tokenizer(processed, return_tensors="pt", padding="longest",
                    add_special_tokens=True).to(device)
    with torch.no_grad():
        output = model(**ids)

    embeddings = []
    for i, seq_len in enumerate(lengths):
        # Skip prefix at index 0; residues at [1 : seq_len+1]
        per_residue = output.last_hidden_state[i, 1 : seq_len + 1].float()
        embeddings.append(per_residue.mean(dim=0).cpu())

    return torch.stack(embeddings)
```

## AA → 3Di Translation — Full Configuration

```python
from transformers import T5Tokenizer, AutoModelForSeq2SeqLM
import torch

def translate_aa_to_3di(model, tokenizer, sequences, device):
    """Translate amino acid sequences to 3Di structural tokens."""
    processed = [preprocess_aa(s) for s in sequences]
    lengths = [len(s) for s in sequences]

    ids = tokenizer(processed, return_tensors="pt", padding="longest",
                    add_special_tokens=True).to(device)

    gen_config = {
        "do_sample": True,
        "num_beams": 3,
        "top_p": 0.95,
        "temperature": 1.2,
        "top_k": 6,
        "repetition_penalty": 1.2,
    }

    with torch.no_grad():
        translations = model.generate(
            ids.input_ids,
            attention_mask=ids.attention_mask,
            max_length=max(lengths),
            min_length=min(lengths),
            early_stopping=True,
            num_return_sequences=1,
            **gen_config,
        )

    decoded = tokenizer.batch_decode(translations, skip_special_tokens=True)
    return ["".join(s.split()) for s in decoded]  # remove spaces, get 3Di strings
```

## 3Di → AA Translation — Full Configuration

```python
def translate_3di_to_aa(model, tokenizer, structures, device):
    """Inverse folding: recover amino acid sequences from 3Di strings."""
    processed = [preprocess_3di(s) for s in structures]
    lengths = [len(s) for s in structures]

    ids = tokenizer(processed, return_tensors="pt", padding="longest",
                    add_special_tokens=True).to(device)

    gen_config = {
        "do_sample": True,
        "top_p": 0.90,
        "temperature": 1.1,
        "top_k": 6,
        "repetition_penalty": 1.2,
    }

    with torch.no_grad():
        translations = model.generate(
            ids.input_ids,
            attention_mask=ids.attention_mask,
            max_length=max(lengths),
            min_length=min(lengths),
            early_stopping=True,
            num_return_sequences=1,
            **gen_config,
        )

    decoded = tokenizer.batch_decode(translations, skip_special_tokens=True)
    return ["".join(s.split()) for s in decoded]  # uppercase AA strings
```

## Round-Trip Validation

Check consistency of AA → 3Di → AA translation:

```python
from difflib import SequenceMatcher

original_aa = "MKTAYIAKQRQISFVK"

# Forward: AA → 3Di
structures = translate_aa_to_3di(model, tokenizer, [original_aa], device)
print(f"3Di: {structures[0]}")

# Reverse: 3Di → AA
recovered_aa = translate_3di_to_aa(model, tokenizer, structures, device)
print(f"Original:  {original_aa}")
print(f"Recovered: {recovered_aa[0]}")

similarity = SequenceMatcher(None, original_aa, recovered_aa[0]).ratio()
print(f"Recovery rate: {similarity:.2%}")
```

Perfect recovery is not expected — inverse folding is many-to-one (many sequences can fold to the same structure).

## Using 3Di Output with Foldseek

Once you have 3Di strings, you can use them directly with Foldseek for structure-based search without needing PDB files:

```python
# Save 3Di sequences as a FASTA for Foldseek
structures = translate_aa_to_3di(model, tokenizer, sequences, device)
with open("structures_3di.fasta", "w") as f:
    for seq_id, struct in zip(seq_ids, structures):
        f.write(f">{seq_id}\n{struct}\n")

# Then run Foldseek with this file as a "structure" database
# foldseek createdb structures_3di.fasta structureDB --input-format 1
```

## Embedding 3Di Sequences

3Di strings can also be embedded for structure-based similarity search — useful when you have structures but want fast embedding-based comparison:

```python
structures_3di = ["adwkcvpmal", "strmcvpqkl"]
embeddings_3di = embed_sequences(model, tokenizer, structures_3di, device, is_aa=False)
# embeddings_3di: (N, 1024) — structural representations
```

Combining AA and 3Di embeddings (concatenate or average) can improve downstream task performance for structure-aware prediction tasks.

## Performance Notes

- **Embedding speed:** ~35 min for the human proteome (batch-processed, fp16, RTX A6000)
- **Translation speed:** 0.6–2.5s per protein (autoregressive decoding — much slower than embedding)
- For high-throughput translation, process large batches and use GPU
- The full `AutoModelForSeq2SeqLM` uses ~12GB GPU memory in fp16

## Citation

```
Heinzinger, M. et al. (2023). Bilingual language model for protein sequence and structure.
https://doi.org/10.1101/2023.07.23.550085
```
