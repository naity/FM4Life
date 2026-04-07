#!/usr/bin/env python3
"""
Extract cell embeddings from scRNA-seq data using scGPT.

Usage:
    # Basic embedding (whole-human model)
    python embed.py data.h5ad --model-dir save/scGPT_human --output embeddings.h5ad

    # Specify gene name column
    python embed.py data.h5ad --model-dir save/scGPT_human \
      --gene-col gene_name --output embeddings.h5ad

    # Use more HVGs and larger batch size
    python embed.py data.h5ad --model-dir save/scGPT_human \
      --n-top-genes 2000 --batch-size 128 --output embeddings.h5ad

    # Multi-batch: pass batch column for batch-aware preprocessing
    python embed.py data.h5ad --model-dir save/scGPT_human \
      --batch-key batch_id --output embeddings.h5ad

    # Save embeddings as numpy array instead of full h5ad
    python embed.py data.h5ad --model-dir save/scGPT_human \
      --output embeddings.npy --format npy

    # Use average pooling instead of CLS token
    python embed.py data.h5ad --model-dir save/scGPT_human \
      --pooling avg-pool --output embeddings.h5ad

Notes:
    - Requires: pip install scgpt "flash-attn<1.0.5"
    - Model checkpoints: download from the scGPT model zoo (Google Drive).
      Each checkpoint directory must contain vocab.json, best_model.pt, args.json.
    - Gene names must be HGNC symbols. Genes not in the model vocabulary are dropped.
    - Embeddings are stored in adata.obsm["X_scGPT"] in the output h5ad.
    - For downstream analysis: sc.pp.neighbors(adata, use_rep="X_scGPT")
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_model(model_dir: Path, device):
    """Load scGPT model and vocabulary from a checkpoint directory."""
    from scgpt.model import TransformerModel
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    import torch

    vocab_path = model_dir / "vocab.json"
    model_path = model_dir / "best_model.pt"
    config_path = model_dir / "args.json"

    for p in [vocab_path, model_path, config_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint file: {p}")

    vocab = GeneVocab.from_file(vocab_path)
    config = json.load(open(config_path))

    model = TransformerModel(
        ntokens=len(vocab),
        embsize=config.get("embsize", 512),
        nhead=config.get("nheads", 8),
        d_hid=config.get("d_hid", 512),
        nlayers=config.get("nlayers", 12),
        vocab=vocab,
        dropout=config.get("dropout", 0.2),
        pad_token="<pad>",
        pad_value=0,
        do_mvc=False,
        do_dab=False,
    )

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    model = model.to(device)

    return model, vocab


def preprocess(adata, vocab, n_top_genes: int, batch_key: str | None):
    """Filter genes to vocabulary and run scGPT preprocessing pipeline."""
    from scgpt.preprocess import Preprocessor

    # Filter to genes in vocabulary
    n_before = adata.n_vars
    in_vocab = [g for g in adata.var_names if g in vocab]
    adata = adata[:, in_vocab].copy()
    print(f"Genes in vocab: {adata.n_vars}/{n_before}")

    if adata.n_vars == 0:
        raise ValueError(
            "No genes match the model vocabulary. "
            "Ensure gene names are HGNC symbols (e.g. TP53, not ENSG...)."
        )

    preprocessor = Preprocessor(
        use_key="X",
        filter_gene_by_counts=3,
        normalize_total=10000,
        log1p=True,
        subset_hvg=min(n_top_genes, adata.n_vars),
        binning=51,
        result_binned_key="X_binned",
    )
    preprocessor(adata, batch_key=batch_key)

    return adata


def main():
    parser = argparse.ArgumentParser(
        description="Extract scGPT cell embeddings from scRNA-seq data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("h5ad", help="Input AnnData file (.h5ad)")
    parser.add_argument("--model-dir", required=True,
                        help="Path to scGPT checkpoint directory "
                             "(contains vocab.json, best_model.pt, args.json)")
    parser.add_argument("--output", "-o", required=True,
                        help="Output file (.h5ad keeps full AnnData; .npy saves embeddings only)")
    parser.add_argument("--gene-col", default=None,
                        help="Column in adata.var containing gene names "
                             "(default: use adata.var_names directly)")
    parser.add_argument("--n-top-genes", type=int, default=1200,
                        help="Highly variable genes to select (default: 1200)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Inference batch size (default: 64)")
    parser.add_argument("--max-length", type=int, default=1200,
                        help="Max genes per cell / sequence length (default: 1200)")
    parser.add_argument("--pooling", default="cls",
                        choices=["cls", "avg-pool", "w-pool"],
                        help="Cell embedding pooling mode (default: cls)")
    parser.add_argument("--batch-key", default=None,
                        help="adata.obs column with batch labels for multi-batch preprocessing")
    parser.add_argument("--format", default=None, choices=["h5ad", "npy"],
                        help="Output format (inferred from extension if not specified)")
    parser.add_argument("--device", default=None,
                        help="Torch device (default: cuda if available, else cpu)")
    args = parser.parse_args()

    import torch
    import scanpy as sc

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    h5ad_path = Path(args.h5ad)
    if not h5ad_path.exists():
        print(f"ERROR: file not found: {h5ad_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {h5ad_path} ...")
    adata = sc.read_h5ad(h5ad_path)
    print(f"  {adata.n_obs} cells × {adata.n_vars} genes")

    # Set var_names to gene name column if specified
    if args.gene_col:
        if args.gene_col not in adata.var.columns:
            print(f"ERROR: gene column '{args.gene_col}' not in adata.var. "
                  f"Available: {list(adata.var.columns)}", file=sys.stderr)
            sys.exit(1)
        adata.var_names = adata.var[args.gene_col].astype(str)

    # Load model
    model_dir = Path(args.model_dir)
    print(f"Loading model from {model_dir} ...")
    model, vocab = load_model(model_dir, device)
    print(f"  Vocab size: {len(vocab)}")

    # Preprocess
    print(f"Preprocessing (n_top_genes={args.n_top_genes}) ...")
    adata = preprocess(adata, vocab, args.n_top_genes, args.batch_key)
    print(f"  After filtering: {adata.n_obs} cells × {adata.n_vars} genes")

    # Embed
    print(f"Extracting embeddings (pooling={args.pooling}, batch_size={args.batch_size}) ...")
    from scgpt.tasks.cell_emb import get_batch_cell_embeddings

    embeddings = get_batch_cell_embeddings(
        adata,
        cell_embedding_mode=args.pooling,
        model=model,
        vocab=vocab,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    print(f"  Embeddings shape: {embeddings.shape}")
    adata.obsm["X_scGPT"] = embeddings

    # Save
    out_path = Path(args.output)
    fmt = args.format or out_path.suffix.lstrip(".")
    if fmt == "npy":
        np.save(out_path, embeddings)
        print(f"Embeddings saved to {out_path}  shape={embeddings.shape}")
    else:
        out_path = out_path.with_suffix(".h5ad")
        adata.write_h5ad(out_path)
        print(f"AnnData with embeddings saved to {out_path}")
        print("  Access embeddings: adata.obsm['X_scGPT']")
        print("  Downstream: sc.pp.neighbors(adata, use_rep='X_scGPT')")


if __name__ == "__main__":
    main()
