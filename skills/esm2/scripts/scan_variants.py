#!/usr/bin/env python3
"""
Scan all single-site mutations in a protein sequence using ESM2 masked marginals.
Outputs a CSV with columns: mutation, position, wt, mut, score.
Optionally generates a heatmap PNG.

Usage:
    python scan_variants.py MKTAYIAKQRQISFVK
    python scan_variants.py MKTAYIAKQRQISFVK --output scores.csv
    python scan_variants.py MKTAYIAKQRQISFVK --heatmap landscape.png
    python scan_variants.py MKTAYIAKQRQISFVK --variants A2G K4R T3S
    python scan_variants.py MKTAYIAKQRQISFVK --model facebook/esm2_t12_35M_UR50D
"""

import argparse
import sys
import torch
import torch.nn.functional as F
import pandas as pd
from transformers import EsmTokenizer, EsmForMaskedLM

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def scan_all_mutations(model, tokenizer, sequence, batch_size=32, device="cpu"):
    """
    Score all L × 19 single-site substitutions via masked marginals.
    Returns a DataFrame: mutation, position (1-indexed), wt, mut, score.
    Positive score = model prefers mutant over wild-type.
    """
    L = len(sequence)
    masked_seqs = []
    for i in range(L):
        masked = list(sequence)
        masked[i] = tokenizer.mask_token
        masked_seqs.append("".join(masked))

    records = []
    for batch_start in range(0, L, batch_size):
        batch = masked_seqs[batch_start : batch_start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits  # (batch, max_len+2, vocab_size)

        for j, pos in enumerate(range(batch_start, min(batch_start + batch_size, L))):
            # +1 offset for [CLS] token
            log_probs = F.log_softmax(logits[j, pos + 1], dim=-1)
            wt_aa = sequence[pos]
            wt_id = tokenizer.convert_tokens_to_ids(wt_aa)
            for mut_aa in AMINO_ACIDS:
                if mut_aa == wt_aa:
                    continue
                mut_id = tokenizer.convert_tokens_to_ids(mut_aa)
                score = (log_probs[mut_id] - log_probs[wt_id]).item()
                records.append({
                    "mutation": f"{wt_aa}{pos + 1}{mut_aa}",
                    "position": pos + 1,
                    "wt": wt_aa,
                    "mut": mut_aa,
                    "score": score,
                })

    return pd.DataFrame(records)


def score_named_variants(model, tokenizer, sequence, variants, device="cpu"):
    """
    Score a list of named variants in 'A123G' format (wt + 1-indexed position + mut).
    Returns a dict mapping variant string to score.
    """
    results = {}
    for variant in variants:
        wt_aa, mut_aa = variant[0], variant[-1]
        pos = int(variant[1:-1]) - 1  # convert to 0-indexed
        masked = list(sequence)
        masked[pos] = tokenizer.mask_token
        inputs = tokenizer("".join(masked), return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        log_probs = F.log_softmax(logits[0, pos + 1], dim=-1)
        wt_id = tokenizer.convert_tokens_to_ids(wt_aa)
        mut_id = tokenizer.convert_tokens_to_ids(mut_aa)
        results[variant] = (log_probs[mut_id] - log_probs[wt_id]).item()
    return results


def main():
    parser = argparse.ArgumentParser(description="ESM2 zero-shot variant effect scoring")
    parser.add_argument("sequence", help="Wild-type protein sequence (single-letter amino acids)")
    parser.add_argument("--model", default="facebook/esm2_t33_650M_UR50D",
                        help="HuggingFace model ID (default: esm2_t33_650M_UR50D)")
    parser.add_argument("--output", "-o", default=None,
                        help="Save full scan results to this CSV path (default: print top 20)")
    parser.add_argument("--heatmap", default=None,
                        help="Save mutation landscape heatmap to this PNG path")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Masked sequences per forward pass (default: 32)")
    parser.add_argument("--variants", nargs="+", default=None,
                        help="Score specific named variants (e.g. A2G K4R) instead of full scan")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model: {args.model}  |  Device: {device}  |  Sequence length: {len(args.sequence)}", flush=True)

    tokenizer = EsmTokenizer.from_pretrained(args.model)
    model = EsmForMaskedLM.from_pretrained(args.model).eval().to(device)

    if args.variants:
        scores = score_named_variants(model, tokenizer, args.sequence, args.variants, device)
        for variant, score in sorted(scores.items(), key=lambda x: -x[1]):
            print(f"{variant:>10s}  {score:+.4f}")
        return

    print("Scanning all single-site mutations...", flush=True)
    df = scan_all_mutations(model, tokenizer, args.sequence, args.batch_size, device)

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Saved {len(df)} scores → {args.output}")
    else:
        print("\nTop 20 beneficial mutations:")
        print(df.sort_values("score", ascending=False).head(20).to_string(index=False))

    if args.heatmap:
        import matplotlib.pyplot as plt

        pivot = df.pivot(index="mut", columns="position", values="score")
        fig, ax = plt.subplots(figsize=(max(8, len(args.sequence) * 0.5), 6))
        im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
        ax.set_xticks(range(len(args.sequence)))
        ax.set_xticklabels(
            [f"{aa}{i + 1}" for i, aa in enumerate(args.sequence)],
            rotation=90, fontsize=8,
        )
        ax.set_yticks(range(len(AMINO_ACIDS)))
        ax.set_yticklabels(AMINO_ACIDS)
        plt.colorbar(im, label="log P(mut) / P(wt)")
        ax.set_title("ESM2 Zero-Shot Mutation Landscape")
        plt.tight_layout()
        plt.savefig(args.heatmap, dpi=150)
        print(f"Heatmap saved → {args.heatmap}")


if __name__ == "__main__":
    main()
