#!/usr/bin/env python3
"""
Generate or complete protein sequences/structures with ESM3 (EvolutionaryScale).
Use '_' in the input sequence to mark positions to generate.

Usage:
    # Complete a masked sequence
    python generate.py "MPRTK______LIVHSP"

    # Generate 5 diverse samples
    python generate.py "MPRTK______LIVHSP" --num-samples 5 --temperature 0.9

    # Predict structure from sequence, save PDB
    python generate.py "MPRTKEINDAGLIVHSP" --track structure --output predicted.pdb

    # Inverse folding: design a sequence for a target structure
    python generate.py --from-pdb target.pdb --track sequence --output designed.fasta

    # Use a Forge API model (7B or 98B)
    python generate.py "MPRT____KEND" --model esm3-medium-2024-08 --forge-token <token>

    # Generate from scratch (fully masked)
    python generate.py --length 120 --num-samples 3 --output designs.fasta
"""

import argparse
from pathlib import Path


def load_model(model_name, forge_token=None):
    if forge_token:
        from esm.sdk.forge import ESM3ForgeInferenceClient
        print(f"Connecting to Forge API: {model_name}")
        return ESM3ForgeInferenceClient(
            model=model_name,
            url="https://forge.evolutionaryscale.ai",
            token=forge_token,
        )
    else:
        import torch
        from esm.models.esm3 import ESM3
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {model_name} locally on {device}...")
        model = ESM3.from_pretrained(model_name).to(device)
        model.eval()
        return model


def main():
    parser = argparse.ArgumentParser(
        description="ESM3 protein generation and inverse folding",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "sequence", nargs="?", default=None,
        help="Input sequence; use '_' for positions to generate",
    )
    parser.add_argument("--from-pdb", default=None, help="Load protein from a PDB file")
    parser.add_argument("--length", type=int, default=None,
                        help="Generate a de novo protein of this length (fully masked)")
    parser.add_argument(
        "--track", choices=["sequence", "structure", "function"], default="sequence",
        help="Which modality to generate (default: sequence)",
    )
    parser.add_argument(
        "--model", default="esm3-sm-open-v1",
        help="Model name (default: esm3-sm-open-v1). For Forge models provide --forge-token.",
    )
    parser.add_argument("--forge-token", default=None,
                        help="EvolutionaryScale Forge API token (required for 7B/98B models)")
    parser.add_argument(
        "--num-steps", type=int, default=None,
        help="Demasking steps (default: n_masked // 2, minimum 8)",
    )
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature: 0=deterministic, 1=diverse (default: 0.7)")
    parser.add_argument("--num-samples", type=int, default=1,
                        help="Number of independent samples to generate (default: 1)")
    parser.add_argument(
        "--output", "-o", default=None,
        help="Output path: .fasta for sequences, .pdb for structure. Default: print to stdout.",
    )
    args = parser.parse_args()

    from esm.sdk.api import ESMProtein, GenerationConfig

    # Build input protein
    if args.length:
        protein = ESMProtein(sequence="_" * args.length)
    elif args.from_pdb:
        protein = ESMProtein.from_pdb(args.from_pdb)
        if args.track == "sequence":
            protein.sequence = None  # inverse folding
            print(f"Loaded PDB: {args.from_pdb} — running inverse folding")
    elif args.sequence:
        protein = ESMProtein(sequence=args.sequence)
    else:
        parser.error("Provide a sequence, --from-pdb, or --length")

    # Determine num_steps
    n_masked = (protein.sequence or "").count("_") if protein.sequence else 0
    if args.track == "structure":
        n_masked = len(protein.sequence) if protein.sequence else 0
    num_steps = args.num_steps or max(8, n_masked // 2)

    config = GenerationConfig(
        track=args.track,
        num_steps=num_steps,
        temperature=args.temperature,
        condition_on_coordinates_only=(args.track == "sequence" and args.from_pdb is not None),
    )
    print(f"Track: {args.track}  |  Steps: {num_steps}  |  Temperature: {args.temperature}")

    model = load_model(args.model, args.forge_token)

    results = []
    for i in range(args.num_samples):
        result = model.generate(protein, config)
        results.append(result)
        if args.num_samples > 1:
            print(f"Sample {i + 1}/{args.num_samples}: {result.sequence}")
        else:
            print(result.sequence)

    if args.output:
        out = Path(args.output)
        if out.suffix == ".pdb":
            with open(out, "w") as f:
                f.write(results[0].to_pdb())
            print(f"Structure saved → {out}")
        else:
            with open(out, "w") as f:
                for i, r in enumerate(results):
                    f.write(f">sample_{i + 1}\n{r.sequence}\n")
            print(f"Sequences saved → {out}  ({len(results)} samples)")


if __name__ == "__main__":
    main()
