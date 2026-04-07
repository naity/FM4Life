#!/usr/bin/env python3
"""
Batch protein embedding with ESM2 (HuggingFace transformers).
Reads sequences from a FASTA file and saves per-sequence mean-pooled embeddings.

Usage:
    python embed.py sequences.fasta --output embeddings.npy
    python embed.py sequences.fasta --output embeddings.h5 --format hdf5
    python embed.py sequences.fasta --model facebook/esm2_t12_35M_UR50D --batch-size 16
    python embed.py sequences.fasta --output embeddings.npy --layer 20 --normalize
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import EsmTokenizer, EsmModel


def parse_fasta(path):
    """Parse a FASTA file into (ids, sequences) lists."""
    ids, seqs = [], []
    current_id, current_seq = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_id:
                    ids.append(current_id)
                    seqs.append("".join(current_seq))
                current_id = line[1:].split()[0]
                current_seq = []
            elif line:
                current_seq.append(line)
    if current_id:
        ids.append(current_id)
        seqs.append("".join(current_seq))
    return ids, seqs


def get_embeddings(model, tokenizer, sequences, batch_size=8, device="cpu", layer=None):
    """
    Compute mean-pooled per-sequence embeddings.

    Args:
        layer: if None, uses last hidden state; otherwise uses that transformer layer index
               (1-indexed from 1..N_layers; use middle layers for evolutionary/functional tasks)
    """
    all_embeddings = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i : i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=(layer is not None))

        hidden = (
            outputs.hidden_states[layer]
            if layer is not None
            else outputs.last_hidden_state
        )  # (batch, max_len+2, hidden_dim)

        mask = inputs["attention_mask"]
        for j in range(len(batch)):
            # Sequence length excluding [CLS] and [EOS] special tokens
            seq_len = mask[j].sum().item() - 2
            per_residue = hidden[j, 1 : seq_len + 1]  # (L, hidden_dim)
            per_sequence = per_residue.mean(dim=0)     # (hidden_dim,)
            all_embeddings.append(per_sequence.cpu().float())

        if (i // batch_size) % 10 == 0:
            print(f"  Processed {min(i + batch_size, len(sequences))}/{len(sequences)}", flush=True)

    return torch.stack(all_embeddings)  # (N, hidden_dim)


def main():
    parser = argparse.ArgumentParser(description="Batch ESM2 protein embedding")
    parser.add_argument("fasta", help="Input FASTA file")
    parser.add_argument("--output", "-o", required=True, help="Output file (.npy or .h5/.hdf5)")
    parser.add_argument(
        "--model", default="facebook/esm2_t33_650M_UR50D",
        help="HuggingFace model ID (default: esm2_t33_650M_UR50D)",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Sequences per batch (default: 8)")
    parser.add_argument(
        "--layer", type=int, default=None,
        help="Extract from specific transformer layer (default: last). "
             "Middle layers (e.g. 20 for 650M) can be better for functional tasks.",
    )
    parser.add_argument("--normalize", action="store_true", help="L2-normalize embeddings before saving")
    parser.add_argument("--format", choices=["npy", "hdf5"], default=None,
                        help="Output format (default: inferred from file extension)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}  |  Model: {args.model}")

    ids, sequences = parse_fasta(args.fasta)
    print(f"Sequences: {len(sequences)}")

    print("Loading model...")
    tokenizer = EsmTokenizer.from_pretrained(args.model)
    model = EsmModel.from_pretrained(args.model).eval().to(device)

    print("Computing embeddings...")
    embeddings = get_embeddings(
        model, tokenizer, sequences,
        batch_size=args.batch_size,
        device=device,
        layer=args.layer,
    )

    if args.normalize:
        embeddings = F.normalize(embeddings, dim=-1)
        print("L2-normalized.")

    out_path = Path(args.output)
    fmt = args.format or ("hdf5" if out_path.suffix in (".h5", ".hdf5") else "npy")

    if fmt == "hdf5":
        import h5py
        with h5py.File(out_path, "w") as f:
            for seq_id, emb in zip(ids, embeddings):
                f.create_dataset(seq_id, data=emb.numpy())
        print(f"Saved HDF5: {out_path}  ({len(ids)} sequences)")
    else:
        np.save(out_path, embeddings.numpy())
        ids_path = out_path.with_suffix(".ids.txt")
        ids_path.write_text("\n".join(ids))
        print(f"Saved embeddings: {out_path}  (shape: {tuple(embeddings.shape)})")
        print(f"Saved IDs:        {ids_path}")


if __name__ == "__main__":
    main()
