#!/usr/bin/env python3
"""
Batch protein embedding with ProtT5 (Rostlab).
Reads sequences from a FASTA file and saves per-sequence mean-pooled embeddings.

Usage:
    python embed.py sequences.fasta --output embeddings.npy
    python embed.py sequences.fasta --output embeddings.h5 --format hdf5
    python embed.py sequences.fasta --model Rostlab/prot_bert_bfd --output embeddings.npy
    python embed.py sequences.fasta --output embeddings.npy --normalize
"""

import argparse
import re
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


def preprocess(sequences):
    """Space-separate AAs and replace rare/ambiguous residues with X."""
    return [" ".join(list(re.sub(r"[UZOB]", "X", s.upper()))) for s in sequences]


def is_bert_model(model_name):
    return "bert" in model_name.lower()


def load_model_and_tokenizer(model_name, device):
    if is_bert_model(model_name):
        from transformers import BertTokenizer, BertModel
        print(f"Loading ProtBERT: {model_name}")
        tokenizer = BertTokenizer.from_pretrained(model_name, do_lower_case=False)
        model = BertModel.from_pretrained(model_name).to(device).eval()
    else:
        from transformers import T5Tokenizer, T5EncoderModel
        print(f"Loading ProtT5 encoder: {model_name}")
        tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
        model = T5EncoderModel.from_pretrained(model_name).to(device)
        if device.type == "cpu":
            model = model.float()
        model.eval()
    return tokenizer, model


def get_embeddings_t5(model, tokenizer, sequences, device, batch_size):
    """ProtT5 embedding: no leading special token, trailing EOS stripped by [:seq_len]."""
    processed = preprocess(sequences)
    lengths = [len(s) for s in sequences]
    all_embeddings = []

    for i in range(0, len(processed), batch_size):
        batch = processed[i : i + batch_size]
        batch_lens = lengths[i : i + batch_size]

        ids = tokenizer(batch, return_tensors="pt", padding="longest",
                        add_special_tokens=True).to(device)
        with torch.no_grad():
            output = model(**ids)

        for j, seq_len in enumerate(batch_lens):
            per_residue = output.last_hidden_state[j, :seq_len].float()
            all_embeddings.append(per_residue.mean(dim=0).cpu())

        _log_progress(i, batch_size, len(sequences))

    return torch.stack(all_embeddings)


def get_embeddings_bert(model, tokenizer, sequences, device, batch_size):
    """ProtBERT embedding: strip leading [CLS] and trailing [SEP]."""
    processed = preprocess(sequences)
    lengths = [len(s) for s in sequences]
    all_embeddings = []

    for i in range(0, len(processed), batch_size):
        batch = processed[i : i + batch_size]
        batch_lens = lengths[i : i + batch_size]

        ids = tokenizer(batch, return_tensors="pt", padding="longest",
                        add_special_tokens=True).to(device)
        with torch.no_grad():
            output = model(**ids)

        for j, seq_len in enumerate(batch_lens):
            # [CLS] at index 0, residues at 1..seq_len, [SEP] after
            per_residue = output.last_hidden_state[j, 1 : seq_len + 1].float()
            all_embeddings.append(per_residue.mean(dim=0).cpu())

        _log_progress(i, batch_size, len(sequences))

    return torch.stack(all_embeddings)


def _log_progress(i, batch_size, total):
    done = min(i + batch_size, total)
    if done % max(1, (total // 10)) < batch_size or done == total:
        print(f"  Processed {done}/{total}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Batch ProtT5/ProtBERT protein embedding")
    parser.add_argument("fasta", help="Input FASTA file")
    parser.add_argument("--output", "-o", required=True, help="Output file (.npy or .h5/.hdf5)")
    parser.add_argument(
        "--model", default="Rostlab/prot_t5_xl_half_uniref50-enc",
        help="HuggingFace model ID (default: prot_t5_xl_half_uniref50-enc)",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--normalize", action="store_true", help="L2-normalize embeddings")
    parser.add_argument("--format", choices=["npy", "hdf5"], default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Model: {args.model}")

    ids_list, sequences = parse_fasta(args.fasta)
    print(f"Sequences: {len(sequences)}")

    tokenizer, model = load_model_and_tokenizer(args.model, device)

    print("Computing embeddings...")
    if is_bert_model(args.model):
        embeddings = get_embeddings_bert(model, tokenizer, sequences, device, args.batch_size)
    else:
        embeddings = get_embeddings_t5(model, tokenizer, sequences, device, args.batch_size)

    if args.normalize:
        embeddings = F.normalize(embeddings, dim=-1)
        print("L2-normalized.")

    out_path = Path(args.output)
    fmt = args.format or ("hdf5" if out_path.suffix in (".h5", ".hdf5") else "npy")

    if fmt == "hdf5":
        import h5py
        with h5py.File(out_path, "w") as f:
            for seq_id, emb in zip(ids_list, embeddings):
                f.create_dataset(seq_id, data=emb.numpy())
        print(f"Saved HDF5: {out_path}  ({len(ids_list)} sequences)")
    else:
        np.save(out_path, embeddings.numpy())
        ids_path = out_path.with_suffix(".ids.txt")
        ids_path.write_text("\n".join(ids_list))
        print(f"Saved embeddings: {out_path}  (shape: {tuple(embeddings.shape)})")
        print(f"Saved IDs:        {ids_path}")


if __name__ == "__main__":
    main()
