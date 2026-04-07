#!/usr/bin/env python3
"""
Embed RNA sequences with RNA-FM or mRNA-FM.

Usage:
    # Mean-pooled embeddings (default) → .npy
    python embed.py sequences.fasta --output embeddings.npy

    # Per-token embeddings → HDF5
    python embed.py sequences.fasta --output embeddings.h5 --per-token

    # mRNA model
    python embed.py mrna.fasta --model mrna_fm_t12 --output embeddings.npy

    # Extract from a specific layer
    python embed.py sequences.fasta --layer 6 --output layer6.npy

    # BOS (CLS) token representation
    python embed.py sequences.fasta --pooling bos --output cls_embs.npy

    # Larger batch size (faster on big GPU)
    python embed.py sequences.fasta --batch-size 32 --output embeddings.npy

Notes:
    - Requires: pip install rna-fm biopython
    - Sequences must use RNA alphabet: A, C, G, U (not T).
    - Maximum sequence length: 1024 nucleotides. Longer sequences are truncated.
    - Mean pooling excludes padding tokens but includes BOS/EOS positions.
      Use --per-token and slice [1:-1] if you need truly per-residue embeddings.
    - mRNA-FM uses 3-mer (codon) tokenization; sequence length should be divisible by 3.
    - IDs are saved alongside embeddings as a .ids.txt file.
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def load_fasta(path: str) -> list[tuple[str, str]]:
    """Load sequences from a FASTA file. Returns list of (id, sequence) tuples."""
    from Bio import SeqIO
    sequences = []
    for rec in SeqIO.parse(path, "fasta"):
        seq = str(rec.seq).upper().replace("T", "U")  # ensure RNA alphabet
        sequences.append((rec.id, seq))
    return sequences


def embed_batch(model, alphabet, sequences: list[tuple[str, str]],
                layer: int, pooling: str, max_length: int, device) -> np.ndarray:
    """Embed a single batch of sequences. Returns (batch, dim) or list of arrays."""
    import torch

    batch_converter = alphabet.get_batch_converter()

    # Truncate sequences to max_length
    truncated = [(sid, seq[:max_length]) for sid, seq in sequences]
    _, _, batch_tokens = batch_converter(truncated)
    batch_tokens = batch_tokens.to(device)

    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[layer])

    token_embs = results["representations"][layer]  # (batch, seq_len, dim)
    padding_idx = alphabet.padding_idx

    if pooling == "mean":
        mask = (batch_tokens != padding_idx).float().unsqueeze(-1)
        embs = (token_embs * mask).sum(dim=1) / mask.sum(dim=1)
        return embs.cpu().numpy()  # (batch, dim)

    elif pooling == "bos":
        return token_embs[:, 0, :].cpu().numpy()  # (batch, dim)

    elif pooling == "per-token":
        # Return list of variable-length arrays, one per sequence
        out = []
        for i, (_, seq) in enumerate(truncated):
            seq_len = len(seq)
            # Strip BOS (pos 0) and EOS (last non-pad pos) → pure residue embeddings
            per_res = token_embs[i, 1:seq_len + 1].cpu().numpy()  # (seq_len, dim)
            out.append(per_res)
        return out

    else:
        raise ValueError(f"Unknown pooling mode: {pooling}")


def main():
    parser = argparse.ArgumentParser(
        description="Embed RNA sequences with RNA-FM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("fasta", help="Input FASTA file (RNA sequences)")
    parser.add_argument("--output", "-o", required=True,
                        help="Output file: .npy for mean/bos pooling, .h5 for per-token")
    parser.add_argument("--model", default="rna_fm_t12",
                        choices=["rna_fm_t12", "mrna_fm_t12"],
                        help="Model to use (default: rna_fm_t12)")
    parser.add_argument("--layer", type=int, default=12,
                        help="Transformer layer to extract (0–12; default: 12)")
    parser.add_argument("--pooling", default="mean",
                        choices=["mean", "bos"],
                        help="Pooling for fixed-size embeddings (default: mean). "
                             "Ignored if --per-token is set.")
    parser.add_argument("--per-token", action="store_true",
                        help="Save per-residue embeddings (variable length). "
                             "Output must be .h5")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Sequences per GPU batch (default: 8)")
    parser.add_argument("--max-length", type=int, default=1024,
                        help="Truncate sequences to this length (default: 1024)")
    parser.add_argument("--device", default=None,
                        help="Torch device (default: cuda if available, else cpu)")
    args = parser.parse_args()

    import torch

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Resolve pooling
    pooling = "per-token" if args.per_token else args.pooling
    if pooling == "per-token":
        out_path = Path(args.output).with_suffix(".h5")
        if not args.output.endswith(".h5"):
            print(f"Note: per-token output requires HDF5 — saving to {out_path}")
    else:
        out_path = Path(args.output)

    # Load sequences
    fasta_path = Path(args.fasta)
    if not fasta_path.exists():
        print(f"ERROR: file not found: {fasta_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading sequences from {fasta_path} ...")
    sequences = load_fasta(str(fasta_path))
    print(f"  {len(sequences)} sequences loaded")

    # Warn about long sequences
    long_seqs = [(sid, len(seq)) for sid, seq in sequences if len(seq) > args.max_length]
    if long_seqs:
        print(f"  WARNING: {len(long_seqs)} sequence(s) exceed max_length={args.max_length} "
              f"and will be truncated.")

    # Load model
    import fm
    print(f"Loading {args.model} ...")
    if args.model == "rna_fm_t12":
        model, alphabet = fm.pretrained.rna_fm_t12()
    else:
        model, alphabet = fm.pretrained.mrna_fm_t12()
    model = model.to(device).eval()

    embed_dim = 640 if args.model == "rna_fm_t12" else 1280
    print(f"  Embedding dim: {embed_dim}  Layer: {args.layer}  Pooling: {pooling}")

    # Embed in batches
    all_ids = []
    all_embs_pooled = []   # for mean/bos
    all_embs_pertok = {}   # for per-token

    n_batches = (len(sequences) + args.batch_size - 1) // args.batch_size
    for batch_idx in range(0, len(sequences), args.batch_size):
        batch = sequences[batch_idx:batch_idx + args.batch_size]
        batch_num = batch_idx // args.batch_size + 1
        print(f"  Batch {batch_num}/{n_batches} ({len(batch)} seqs) ...", end="\r")

        result = embed_batch(model, alphabet, batch, args.layer, pooling,
                             args.max_length, device)

        ids = [sid for sid, _ in batch]
        all_ids.extend(ids)

        if pooling == "per-token":
            for sid, emb in zip(ids, result):
                all_embs_pertok[sid] = emb
        else:
            all_embs_pooled.append(result)

    print()  # newline after \r

    # Save
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if pooling == "per-token":
        import h5py
        with h5py.File(out_path, "w") as f:
            for sid, emb in all_embs_pertok.items():
                f.create_dataset(sid, data=emb)
        print(f"Per-token embeddings saved to {out_path}")
        print(f"  Access: h5py.File('{out_path}')['sequence_id'][:]  → (seq_len, {embed_dim})")
    else:
        embs = np.concatenate(all_embs_pooled, axis=0)
        np.save(out_path, embs)

        # Save IDs alongside
        ids_path = out_path.with_suffix(".ids.txt")
        ids_path.write_text("\n".join(all_ids))

        print(f"Embeddings saved to {out_path}  shape={embs.shape}")
        print(f"IDs saved to {ids_path}")

    print(f"Done. {len(all_ids)} sequences embedded.")


if __name__ == "__main__":
    main()
