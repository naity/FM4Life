#!/usr/bin/env python3
"""
Protein sequence-structure translation with ProstT5 (Rostlab).
Supports AA → 3Di ("folding"), 3Di → AA ("inverse folding"), and embedding extraction.

Usage:
    # Predict 3Di structural tokens from amino acid sequences
    python translate.py sequences.fasta --direction aa2fold --output structures.fasta

    # Recover amino acid sequences from 3Di structural tokens
    python translate.py structures.fasta --direction fold2aa --output recovered.fasta

    # Extract embeddings (AA sequences)
    python translate.py sequences.fasta --direction embed --output embeddings.npy

    # Embed 3Di sequences
    python translate.py structures.fasta --direction embed3di --output embeddings_3di.npy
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
                current_seq.append(line.strip())
    if current_id:
        ids.append(current_id)
        seqs.append("".join(current_seq))
    return ids, seqs


def preprocess_aa(sequences):
    return ["<AA2fold> " + " ".join(list(re.sub(r"[UZOB]", "X", s.upper()))) for s in sequences]


def preprocess_3di(sequences):
    return ["<fold2AA> " + " ".join(list(s.lower())) for s in sequences]


def load_tokenizer(model_name):
    from transformers import T5Tokenizer
    return T5Tokenizer.from_pretrained(model_name, do_lower_case=False)


def load_encoder(model_name, device):
    from transformers import T5EncoderModel
    model = T5EncoderModel.from_pretrained(model_name).to(device)
    model.half() if device.type == "cuda" else model.float()
    return model.eval()


def load_seq2seq(model_name, device):
    from transformers import AutoModelForSeq2SeqLM
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.half() if device.type == "cuda" else model.float()
    return model.eval()


def embed(encoder, tokenizer, sequences, processed, device):
    """Extract per-sequence mean-pooled embeddings. Skips prefix token at index 0."""
    lengths = [len(s) for s in sequences]
    ids = tokenizer(processed, return_tensors="pt", padding="longest",
                    add_special_tokens=True).to(device)
    with torch.no_grad():
        output = encoder(**ids)
    embeddings = []
    for i, seq_len in enumerate(lengths):
        per_residue = output.last_hidden_state[i, 1 : seq_len + 1].float()
        embeddings.append(per_residue.mean(dim=0).cpu())
    return torch.stack(embeddings)


def translate(model, tokenizer, processed, lengths, device, gen_config):
    """Batch translate sequences. Returns list of decoded strings (spaces removed)."""
    ids = tokenizer(processed, return_tensors="pt", padding="longest",
                    add_special_tokens=True).to(device)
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
    return ["".join(s.split()) for s in decoded]


GEN_CONFIG_AA2FOLD = {
    "do_sample": True,
    "num_beams": 3,
    "top_p": 0.95,
    "temperature": 1.2,
    "top_k": 6,
    "repetition_penalty": 1.2,
}

GEN_CONFIG_FOLD2AA = {
    "do_sample": True,
    "top_p": 0.90,
    "temperature": 1.1,
    "top_k": 6,
    "repetition_penalty": 1.2,
}


def save_fasta(path, ids, sequences):
    with open(path, "w") as f:
        for seq_id, seq in zip(ids, sequences):
            f.write(f">{seq_id}\n{seq}\n")


def main():
    parser = argparse.ArgumentParser(
        description="ProstT5 protein sequence-structure translation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("fasta", help="Input FASTA file")
    parser.add_argument(
        "--direction", required=True,
        choices=["aa2fold", "fold2aa", "embed", "embed3di"],
        help=(
            "aa2fold: AA→3Di structure tokens | "
            "fold2aa: 3Di→AA inverse folding | "
            "embed: AA embeddings | "
            "embed3di: 3Di embeddings"
        ),
    )
    parser.add_argument("--output", "-o", required=True,
                        help="Output file (.fasta for translations, .npy/.h5 for embeddings)")
    parser.add_argument("--model", default="Rostlab/ProstT5",
                        help="HuggingFace model ID (default: Rostlab/ProstT5)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Sequences per batch for translation (default: 8)")
    parser.add_argument("--normalize", action="store_true",
                        help="L2-normalize embeddings (only for embed/embed3di)")
    parser.add_argument("--format", choices=["npy", "hdf5"], default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Direction: {args.direction}  |  Model: {args.model}")

    ids_list, sequences = parse_fasta(args.fasta)
    print(f"Sequences: {len(sequences)}")

    tokenizer = load_tokenizer(args.model)
    out_path = Path(args.output)

    if args.direction in ("embed", "embed3di"):
        encoder = load_encoder(args.model, device)
        processed = preprocess_aa(sequences) if args.direction == "embed" else preprocess_3di(sequences)

        print("Computing embeddings...")
        all_embeddings = []
        for i in range(0, len(sequences), args.batch_size):
            batch_seqs = sequences[i : i + args.batch_size]
            batch_proc = processed[i : i + args.batch_size]
            embs = embed(encoder, tokenizer, batch_seqs, batch_proc, device)
            all_embeddings.append(embs)
            print(f"  {min(i + args.batch_size, len(sequences))}/{len(sequences)}", flush=True)

        embeddings = torch.cat(all_embeddings, dim=0)
        if args.normalize:
            embeddings = F.normalize(embeddings, dim=-1)

        fmt = args.format or ("hdf5" if out_path.suffix in (".h5", ".hdf5") else "npy")
        if fmt == "hdf5":
            import h5py
            with h5py.File(out_path, "w") as f:
                for seq_id, emb in zip(ids_list, embeddings):
                    f.create_dataset(seq_id, data=emb.numpy())
            print(f"Saved HDF5: {out_path}")
        else:
            np.save(out_path, embeddings.numpy())
            out_path.with_suffix(".ids.txt").write_text("\n".join(ids_list))
            print(f"Saved embeddings: {out_path}  (shape: {tuple(embeddings.shape)})")

    else:
        model = load_seq2seq(args.model, device)
        gen_config = GEN_CONFIG_AA2FOLD if args.direction == "aa2fold" else GEN_CONFIG_FOLD2AA
        processed = preprocess_aa(sequences) if args.direction == "aa2fold" else preprocess_3di(sequences)
        lengths = [len(s) for s in sequences]

        print(f"Translating {len(sequences)} sequences...")
        results = []
        for i in range(0, len(sequences), args.batch_size):
            batch_proc = processed[i : i + args.batch_size]
            batch_lens = lengths[i : i + args.batch_size]
            outputs = translate(model, tokenizer, batch_proc, batch_lens, device, gen_config)
            results.extend(outputs)
            print(f"  {min(i + args.batch_size, len(sequences))}/{len(sequences)}", flush=True)

        save_fasta(out_path, ids_list, results)
        print(f"Saved translations → {out_path}  ({len(results)} sequences)")
        print(f"Example output: {results[0][:40]}...")


if __name__ == "__main__":
    main()
