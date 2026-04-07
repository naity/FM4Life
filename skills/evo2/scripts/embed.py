#!/usr/bin/env python3
"""
Extract Evo2 embeddings from DNA sequences in a FASTA file.

Usage:
    # Embed sequences, save as numpy (one row per sequence, mean-pooled)
    python embed.py sequences.fasta --output embeddings.npy

    # Save as HDF5 with sequence IDs as dataset names
    python embed.py sequences.fasta --output embeddings.h5

    # L2-normalize before saving (for cosine similarity / FAISS)
    python embed.py sequences.fasta --output embeddings.npy --normalize

    # Choose a different embedding layer
    python embed.py sequences.fasta --layer blocks.31 --output embeddings.npy

    # Per-token embeddings (not mean-pooled) — saved to HDF5 only
    python embed.py sequences.fasta --output embeddings.h5 --per-token

    # Use a smaller model
    python embed.py sequences.fasta --model evo2_1b_base --output embeddings.npy

    # Compute positional entropy instead of embeddings
    python embed.py sequences.fasta --entropy --output entropy.npy

Output shapes:
    .npy (mean-pooled):  (N, hidden_dim)
    .h5  (mean-pooled):  each dataset is shape (hidden_dim,), keyed by sequence ID
    .h5  (per-token):    each dataset is shape (seq_len, hidden_dim), keyed by sequence ID
    entropy .npy:        (N, max_seq_len) — padded with NaN for shorter sequences
"""

import argparse
import sys
from pathlib import Path


def load_fasta(path: str) -> list[tuple[str, str]]:
    """Load FASTA → list of (id, sequence)."""
    from Bio import SeqIO
    entries = []
    for rec in SeqIO.parse(path, "fasta"):
        entries.append((rec.id, str(rec.seq).upper()))
    return entries


def get_device():
    import torch
    if torch.cuda.is_available():
        return 'cuda:0'
    print("WARNING: CUDA not available, running on CPU. This will be slow.", file=sys.stderr)
    return 'cpu'


def main():
    parser = argparse.ArgumentParser(
        description="Extract Evo2 embeddings from FASTA sequences",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("fasta", help="Input FASTA file")
    parser.add_argument("--output", "-o", required=True,
                        help="Output file (.npy or .h5)")
    parser.add_argument("--model", default="evo2_7b",
                        help="Evo2 checkpoint (default: evo2_7b)")
    parser.add_argument("--layer", default="blocks.28.mlp.l3",
                        help="Layer to extract embeddings from "
                             "(default: blocks.28.mlp.l3)")
    parser.add_argument("--normalize", action="store_true",
                        help="L2-normalize embeddings before saving")
    parser.add_argument("--per-token", action="store_true",
                        help="Save per-token embeddings (HDF5 only; not mean-pooled)")
    parser.add_argument("--entropy", action="store_true",
                        help="Compute positional entropy instead of embeddings")
    parser.add_argument("--max-length", type=int, default=None,
                        help="Truncate sequences longer than this (default: no limit)")
    args = parser.parse_args()

    if args.per_token and not args.output.endswith('.h5'):
        parser.error("--per-token requires HDF5 output (--output embeddings.h5)")

    # Load sequences
    print(f"Loading sequences: {args.fasta}")
    entries = load_fasta(args.fasta)
    if not entries:
        print("No sequences found.", file=sys.stderr)
        sys.exit(1)
    print(f"  {len(entries)} sequences loaded.")

    if args.max_length:
        truncated = sum(1 for _, s in entries if len(s) > args.max_length)
        if truncated:
            print(f"  Truncating {truncated} sequences to {args.max_length} bp.")
        entries = [(id_, seq[:args.max_length]) for id_, seq in entries]

    # Load model
    print(f"Loading model: {args.model}")
    from evo2 import Evo2
    model = Evo2(args.model)
    device = get_device()

    import torch
    import torch.nn.functional as F
    import numpy as np

    out_path = Path(args.output)
    use_hdf5 = out_path.suffix == '.h5'

    if args.entropy:
        # --- Positional entropy mode ---
        from evo2.scoring import positional_entropies

        print("Computing positional entropies...")
        seqs = [s for _, s in entries]
        ids  = [i for i, _ in entries]

        entropies = positional_entropies(
            seqs=seqs,
            model=model.model,
            tokenizer=model.tokenizer,
            prepend_bos=False,
            device=device,
        )

        if use_hdf5:
            import h5py
            with h5py.File(out_path, 'w') as f:
                for seq_id, ent in zip(ids, entropies):
                    f.create_dataset(seq_id, data=ent)
            print(f"Saved per-sequence entropy to {out_path} (HDF5)")
        else:
            max_len = max(len(e) for e in entropies)
            arr = np.full((len(entropies), max_len), np.nan, dtype=np.float32)
            for i, e in enumerate(entropies):
                arr[i, :len(e)] = e
            np.save(out_path, arr)
            print(f"Saved entropy array {arr.shape} to {out_path}")
        return

    # --- Embedding mode ---
    print(f"Extracting embeddings (layer: {args.layer})")

    if use_hdf5:
        import h5py
        f_out = h5py.File(out_path, 'w')
    else:
        all_embeddings = []

    ids = [i for i, _ in entries]

    for idx, (seq_id, seq) in enumerate(entries):
        input_ids = torch.tensor(
            model.tokenizer.tokenize(seq),
            dtype=torch.int,
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            _, emb_dict = model(
                input_ids,
                return_embeddings=True,
                layer_names=[args.layer],
            )

        per_token = emb_dict[args.layer][0].float().cpu()  # (seq_len, hidden_dim)

        if args.per_token:
            emb_data = per_token.numpy()
        else:
            emb_data = per_token.mean(dim=0)  # (hidden_dim,)
            if args.normalize:
                emb_data = F.normalize(emb_data.unsqueeze(0), dim=-1)[0]
            emb_data = emb_data.numpy()

        if use_hdf5:
            f_out.create_dataset(seq_id, data=emb_data)
        else:
            all_embeddings.append(emb_data)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(entries):
            print(f"  [{idx+1}/{len(entries)}] {seq_id}  shape={emb_data.shape}")

        # Periodically clear GPU cache
        if device != 'cpu' and (idx + 1) % 50 == 0:
            torch.cuda.empty_cache()

    if use_hdf5:
        f_out.close()
        print(f"\nSaved embeddings to {out_path} (HDF5, {len(entries)} datasets)")
    else:
        arr = np.stack(all_embeddings, axis=0)
        if args.normalize and not args.per_token:
            # Already normalized per-vector above
            pass
        np.save(out_path, arr)
        print(f"\nSaved embeddings {arr.shape} to {out_path}")
        print(f"  dtype: {arr.dtype}")
        print(f"  norm (first row): {np.linalg.norm(arr[0]):.4f}")

    # Save sequence ID index alongside
    id_path = out_path.with_suffix('.ids.txt')
    id_path.write_text("\n".join(ids))
    print(f"Sequence IDs saved to {id_path}")


if __name__ == "__main__":
    main()
