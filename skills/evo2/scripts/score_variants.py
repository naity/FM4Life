#!/usr/bin/env python3
"""
Score DNA sequence variants with Evo2 via log-likelihood comparison.

Usage:
    # Score all SNVs in a 50bp window centered on a genomic position
    python score_variants.py genome.fasta chr1:230100 \
      --window 50 --flanking 200 --output variants.csv

    # Score named variants (REF>ALT notation, 1-indexed)
    python score_variants.py genome.fasta chr1:230050 \
      --variants T100A G120C A145T \
      --flanking 200 --output scores.csv

    # Score from a simple TSV (chrom, pos, ref, alt — 1-indexed)
    python score_variants.py genome.fasta --tsv mutations.tsv \
      --flanking 200 --output scores.csv

    # Saturation mutagenesis over a window
    python score_variants.py genome.fasta chr1:230100 \
      --window 100 --flanking 150 --output saturation.csv --heatmap sat.png

    # Use a specific model
    python score_variants.py genome.fasta chr1:230100 \
      --model evo2_7b_262k --window 50 --output scores.csv

Notes:
    - Position arguments are 1-indexed genomic coordinates (like VCF/IGV).
    - --flanking controls how much context is given to the model on each side.
      Larger flanking = more context = slower but potentially more accurate.
    - Scores are delta log-likelihood: variant_score - reference_score.
      Negative = variant less likely (potentially deleterious).
    - Reverse complement averaging is on by default (--no-rc to disable).
"""

import argparse
import csv
import sys
from pathlib import Path


def load_genome(fasta_path: str) -> dict[str, str]:
    """Load all sequences from a FASTA file into a dict {chrom: sequence}."""
    from Bio import SeqIO
    genome = {}
    for rec in SeqIO.parse(fasta_path, "fasta"):
        genome[rec.id] = str(rec.seq).upper()
    return genome


def parse_position(pos_str: str) -> tuple[str, int]:
    """Parse 'chr1:230100' → ('chr1', 230100). Position is 1-indexed."""
    if ':' not in pos_str:
        raise ValueError(f"Expected CHROM:POS format, got '{pos_str}'")
    chrom, pos = pos_str.rsplit(':', 1)
    return chrom, int(pos)


def parse_variant(variant_str: str) -> tuple[str, str, int]:
    """
    Parse a variant string like 'T100A' into (ref, alt, 1-indexed-position).
    Format: {REF}{POSITION}{ALT}, e.g. T100A = T→A at position 100.
    """
    import re
    m = re.match(r'^([ACGT]+)(\d+)([ACGT]+)$', variant_str.upper())
    if not m:
        raise ValueError(f"Cannot parse variant '{variant_str}'. Expected format: T100A")
    ref, pos, alt = m.group(1), int(m.group(2)), m.group(3)
    return ref, alt, pos


def get_context(genome: dict, chrom: str, center_1based: int,
                flanking: int) -> tuple[str, int]:
    """
    Extract a context sequence around a 1-based genomic position.

    Returns (context_sequence, local_0based_position_within_context).
    """
    seq = genome.get(chrom)
    if seq is None:
        raise ValueError(f"Chromosome '{chrom}' not found in FASTA. "
                         f"Available: {list(genome.keys())[:5]}")
    pos0 = center_1based - 1          # convert to 0-indexed
    start = max(0, pos0 - flanking)
    end   = min(len(seq), pos0 + flanking + 1)
    context = seq[start:end]
    local_pos = pos0 - start
    return context, local_pos


def score_snvs(model, context: str, local_pos: int,
               batch_size: int = 4, avg_rc: bool = True) -> list[dict]:
    """
    Score all 3 non-reference SNVs at local_pos in context.

    Returns list of dicts with ref, alt, delta_ll.
    """
    ref = context[local_pos]
    alts = [b for b in 'ACGT' if b != ref]

    variants = []
    for alt in alts:
        mut = list(context)
        mut[local_pos] = alt
        variants.append("".join(mut))

    ref_score = model.score_sequences(
        [context], batch_size=1, reduce_method='mean',
        average_reverse_complement=avg_rc,
    )[0]
    var_scores = model.score_sequences(
        variants, batch_size=batch_size, reduce_method='mean',
        average_reverse_complement=avg_rc,
    )

    return [
        {'ref': ref, 'alt': alt, 'ref_ll': ref_score,
         'var_ll': sc, 'delta_ll': sc - ref_score}
        for alt, sc in zip(alts, var_scores)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Score DNA variants with Evo2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("fasta", help="Reference genome FASTA")
    parser.add_argument("position", nargs='?', default=None,
                        metavar="CHROM:POS",
                        help="Genomic position (1-indexed, e.g. chr1:230100)")
    parser.add_argument("--variants", nargs='+', default=None,
                        metavar="T100A",
                        help="Named variants relative to --position window "
                             "(e.g. T100A G120C). Position is 1-indexed within "
                             "the extracted window centered on --position.")
    parser.add_argument("--tsv", default=None, metavar="FILE",
                        help="TSV file with columns: chrom, pos (1-based), ref, alt")
    parser.add_argument("--window", type=int, default=1,
                        help="Number of positions to scan for saturation mutagenesis "
                             "(centered on --position). Default 1 = single position.")
    parser.add_argument("--flanking", type=int, default=200,
                        help="Flanking context on each side of the target (default 200)")
    parser.add_argument("--model", default="evo2_7b",
                        help="Evo2 checkpoint (default: evo2_7b)")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Variants per GPU batch (default 4)")
    parser.add_argument("--no-rc", action="store_true",
                        help="Disable reverse complement averaging")
    parser.add_argument("--output", "-o", required=True,
                        help="Output CSV file")
    parser.add_argument("--heatmap", default=None,
                        help="Optional: save a delta-LL heatmap PNG (requires matplotlib)")
    args = parser.parse_args()

    # Validate input
    if args.position is None and args.tsv is None:
        parser.error("Provide either a CHROM:POS position or --tsv file.")

    # Load genome
    print(f"Loading genome: {args.fasta}")
    genome = load_genome(args.fasta)
    print(f"  {len(genome)} sequences loaded.")

    # Load model
    print(f"Loading model: {args.model}")
    from evo2 import Evo2
    model = Evo2(args.model)

    avg_rc = not args.no_rc
    rows = []

    if args.tsv:
        # --tsv mode: read variants from file
        with open(args.tsv) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('\t')
                if len(parts) < 4:
                    print(f"WARNING: skipping malformed line: {line}", file=sys.stderr)
                    continue
                chrom, pos1, ref, alt = parts[0], int(parts[1]), parts[2].upper(), parts[3].upper()
                context, local_pos = get_context(genome, chrom, pos1, args.flanking)
                if context[local_pos] != ref:
                    print(f"WARNING: reference mismatch at {chrom}:{pos1} "
                          f"(expected {ref}, got {context[local_pos]}). Skipping.",
                          file=sys.stderr)
                    continue
                mut = list(context)
                mut[local_pos] = alt
                ref_score = model.score_sequences(
                    [context], batch_size=1, reduce_method='mean',
                    average_reverse_complement=avg_rc,
                )[0]
                var_score = model.score_sequences(
                    ["".join(mut)], batch_size=1, reduce_method='mean',
                    average_reverse_complement=avg_rc,
                )[0]
                rows.append({
                    'chrom': chrom, 'pos': pos1, 'ref': ref, 'alt': alt,
                    'ref_ll': ref_score, 'var_ll': var_score,
                    'delta_ll': var_score - ref_score,
                })
                print(f"  {chrom}:{pos1} {ref}>{alt}: Δ={var_score - ref_score:.4f}")

    elif args.variants:
        # Named variants relative to --position
        chrom, center = parse_position(args.position)
        context, local_center = get_context(genome, chrom, center, args.flanking)
        print(f"Context: {chrom}:{center} ±{args.flanking}bp (local center={local_center})")

        for var_str in args.variants:
            ref_base, alt_base, local_variant_pos = parse_variant(var_str)
            # local_variant_pos is 1-indexed relative to the window
            pos0 = local_variant_pos - 1
            if pos0 >= len(context):
                print(f"WARNING: variant position {local_variant_pos} out of "
                      f"range ({len(context)} bp context). Skipping.", file=sys.stderr)
                continue
            if context[pos0] != ref_base:
                print(f"WARNING: ref mismatch for {var_str}: "
                      f"expected {ref_base}, got {context[pos0]}. Skipping.", file=sys.stderr)
                continue
            mut = list(context)
            mut[pos0] = alt_base
            ref_score = model.score_sequences(
                [context], batch_size=1, reduce_method='mean',
                average_reverse_complement=avg_rc,
            )[0]
            var_score = model.score_sequences(
                ["".join(mut)], batch_size=1, reduce_method='mean',
                average_reverse_complement=avg_rc,
            )[0]
            genomic_pos = center - local_center + pos0  # approximate absolute pos
            rows.append({
                'chrom': chrom, 'pos': genomic_pos + 1,
                'ref': ref_base, 'alt': alt_base,
                'ref_ll': ref_score, 'var_ll': var_score,
                'delta_ll': var_score - ref_score,
            })
            print(f"  {var_str}: Δ={var_score - ref_score:.4f}")

    else:
        # Saturation mutagenesis: scan all positions in a window
        chrom, center = parse_position(args.position)
        half_w = args.window // 2
        start_1based = center - half_w
        end_1based   = center + (args.window - half_w) - 1

        print(f"Saturation scan: {chrom}:{start_1based}-{end_1based} "
              f"({args.window} positions, ±{args.flanking}bp context each)")

        for pos1 in range(start_1based, end_1based + 1):
            context, local_pos = get_context(genome, chrom, pos1, args.flanking)
            snvs = score_snvs(model, context, local_pos,
                              batch_size=args.batch_size, avg_rc=avg_rc)
            for snv in snvs:
                rows.append({
                    'chrom': chrom, 'pos': pos1,
                    'ref': snv['ref'], 'alt': snv['alt'],
                    'ref_ll': snv['ref_ll'], 'var_ll': snv['var_ll'],
                    'delta_ll': snv['delta_ll'],
                })
            best = min(snvs, key=lambda x: x['delta_ll'])
            print(f"  {chrom}:{pos1} {best['ref']}  "
                  f"most deleterious: {best['ref']}>{best['alt']} Δ={best['delta_ll']:.4f}")

    if not rows:
        print("No variants scored.", file=sys.stderr)
        sys.exit(1)

    # Write CSV
    out_path = Path(args.output)
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['chrom', 'pos', 'ref', 'alt',
                                                'ref_ll', 'var_ll', 'delta_ll'])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} variant scores to {out_path}")

    # Optional heatmap (saturation mutagenesis only)
    if args.heatmap and not args.tsv and not args.variants:
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd

            df = pd.DataFrame(rows)
            positions = sorted(df['pos'].unique())
            bases = list('ACGT')

            matrix = np.zeros((4, len(positions)))
            for j, pos in enumerate(positions):
                ref = df[df['pos'] == pos]['ref'].iloc[0]
                for i, alt in enumerate(bases):
                    if alt == ref:
                        matrix[i, j] = 0.0
                    else:
                        vals = df[(df['pos'] == pos) & (df['alt'] == alt)]['delta_ll']
                        matrix[i, j] = vals.iloc[0] if len(vals) else 0.0

            fig, ax = plt.subplots(figsize=(max(8, len(positions) // 3), 3))
            vmax = max(abs(matrix.min()), abs(matrix.max()))
            im = ax.imshow(matrix, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
            plt.colorbar(im, ax=ax, label='Δ log-likelihood')
            ax.set_yticks(range(4)); ax.set_yticklabels(bases)
            ax.set_xticks(range(len(positions)))
            ax.set_xticklabels(positions, rotation=90, fontsize=7)
            ax.set_xlabel('Genomic position')
            ax.set_ylabel('Alternate base')
            ax.set_title(f'Evo2 saturation mutagenesis — {chrom}:{positions[0]}-{positions[-1]}')
            plt.tight_layout()
            plt.savefig(args.heatmap, dpi=150)
            print(f"Heatmap saved to {args.heatmap}")
        except ImportError:
            print("matplotlib not installed — skipping heatmap.", file=sys.stderr)
        except Exception as e:
            print(f"Heatmap failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
