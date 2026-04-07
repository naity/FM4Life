#!/usr/bin/env python3
"""
Batch protein embedding with ESM-C (EvolutionaryScale Cambrian).
Reads sequences from a FASTA file and saves per-sequence mean-pooled embeddings.

Usage:
    python embed.py sequences.fasta --output embeddings.npy
    python embed.py sequences.fasta --output embeddings.h5 --format hdf5
    python embed.py sequences.fasta --output embeddings.npy --model esmc-300m --normalize
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path


def parse_fasta(path):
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


def get_embeddings(model, sequences, device):
    """
    Mean-pooled per-sequence embeddings for a list of sequences.
    ESM-C output.embeddings is residue-only — no special token stripping needed.
    """
    from esm.sdk.api import ESMProtein

    embeddings = []
    for i, seq in enumerate(sequences):
        protein = ESMProtein(sequence=seq)
        output = model.forward(model.encode(protein))
        # output.embeddings: (1, seq_len, hidden_dim) — residue-only
        emb = output.embeddings[0].mean(dim=0).detach().float()
        embeddings.append(emb)

        if (i + 1) % 50 == 0 or (i + 1) == len(sequences):
            print(f"  Processed {i + 1}/{len(sequences)}", flush=True)

        # Periodically clear GPU cache for large datasets
        if (i + 1) % 200 == 0 and device == "cuda":
            torch.cuda.empty_cache()

    return torch.stack(embeddings)  # (N, hidden_dim)


def main():
    parser = argparse.ArgumentParser(description="Batch ESM-C protein embedding")
    parser.add_argument("fasta", help="Input FASTA file")
    parser.add_argument("--output", "-o", required=True, help="Output file (.npy or .h5/.hdf5)")
    parser.add_argument(
        "--model", default="esmc-600m",
        choices=["esmc-300m", "esmc-600m", "esmc-6b"],
        help="ESM-C model size (default: esmc-600m)",
    )
    parser.add_argument("--normalize", action="store_true",
                        help="L2-normalize embeddings before saving (recommended for similarity search)")
    parser.add_argument("--format", choices=["npy", "hdf5"], default=None,
                        help="Output format (default: inferred from file extension)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}  |  Model: {args.model}")

    ids, sequences = parse_fasta(args.fasta)
    print(f"Sequences: {len(sequences)}")

    from esm.models.esmc import ESMC
    print("Loading model...")
    model = ESMC.from_pretrained(args.model).to(device).eval()

    print("Computing embeddings...")
    embeddings = get_embeddings(model, sequences, device)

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
