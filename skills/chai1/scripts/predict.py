#!/usr/bin/env python3
"""
Predict biomolecular structures with Chai-1.

Usage:
    # Predict a single protein
    python predict.py --protein "MKTAYIAKQRQISFVK" --out output/

    # Protein-ligand complex
    python predict.py --protein "MVNLT..." --ligand "CC(=O)Nc1ccc(O)cc1" --out output/

    # Protein-protein complex
    python predict.py --protein "MKTAY..." --protein "AGLIVH..." --out output/

    # Protein + RNA
    python predict.py --protein "MVNLT..." --rna "AUGCUAGC" --out output/

    # Use MSA server for better accuracy
    python predict.py --protein "MKTAY..." --out output/ --use-msa

    # More samples (default 5)
    python predict.py --protein "MKTAY..." --out output/ --num-samples 10

    # From FASTA file (direct input to chai-lab)
    python predict.py --fasta input.fasta --out output/

    # Print confidence scores for all samples
    python predict.py --fasta complex.fasta --out output/ --report

Notes:
    - Multiple --protein/--rna/--dna/--ligand flags create a complex.
    - Entity names are auto-assigned (protein_0, protein_1, ligand_0, etc.).
    - Ligands use SMILES notation.
    - CCD ligand codes (e.g., ATP) are supported as SMILES alternatives.
    - Requires: pip install chai_lab==0.6.1
    - GPU (CUDA with bfloat16) required. Recommended: A100/H100/L40S.
"""

import argparse
import sys
from pathlib import Path


def build_fasta(proteins: list[str], rnas: list[str], dnas: list[str],
                ligands: list[str], names: dict) -> str:
    """Build Chai-1 FASTA-like input from entity sequences."""
    lines = []
    protein_count = rna_count = dna_count = ligand_count = 0

    for seq in proteins:
        name = names.get(("protein", protein_count), f"protein_{protein_count}")
        lines.append(f">protein|name={name}")
        lines.append(seq)
        protein_count += 1

    for seq in rnas:
        name = names.get(("rna", rna_count), f"rna_{rna_count}")
        lines.append(f">rna|name={name}")
        lines.append(seq)
        rna_count += 1

    for seq in dnas:
        name = names.get(("dna", dna_count), f"dna_{dna_count}")
        lines.append(f">dna|name={name}")
        lines.append(seq)
        dna_count += 1

    for smiles in ligands:
        name = names.get(("ligand", ligand_count), f"ligand_{ligand_count}")
        lines.append(f">ligand|name={name}")
        lines.append(smiles)
        ligand_count += 1

    return "\n".join(lines) + "\n"


def print_report(candidates) -> None:
    """Print a ranked table of confidence scores."""
    print(f"\n{'Rank':>4}  {'Aggregate':>9}  {'pTM':>6}  {'ipTM':>6}  "
          f"{'pLDDT':>6}  Structure")
    print("-" * 75)

    scored = []
    for i, (cif, ranking) in enumerate(zip(candidates.cif_paths, candidates.ranking_data)):
        aggregate = ranking.aggregate_score.item()
        ptm = ranking.ptm_scores.complex_ptm.item()
        iptm = ranking.ptm_scores.interface_ptm.item()
        plddt = candidates.plddt[i].mean().item()
        scored.append((aggregate, ptm, iptm, plddt, cif))

    scored.sort(key=lambda x: x[0], reverse=True)
    for rank, (aggregate, ptm, iptm, plddt, cif) in enumerate(scored):
        print(f"{rank:>4}  {aggregate:>9.3f}  {ptm:>6.3f}  {iptm:>6.3f}  "
              f"{plddt:>6.1f}  {cif.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Predict biomolecular structures with Chai-1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Entity inputs
    entity_group = parser.add_argument_group("Entity inputs (build complex)")
    entity_group.add_argument("--protein", action="append", default=[],
                              metavar="SEQUENCE",
                              help="Protein sequence (repeat for multiple chains)")
    entity_group.add_argument("--rna", action="append", default=[],
                              metavar="SEQUENCE",
                              help="RNA sequence")
    entity_group.add_argument("--dna", action="append", default=[],
                              metavar="SEQUENCE",
                              help="DNA sequence")
    entity_group.add_argument("--ligand", action="append", default=[],
                              metavar="SMILES",
                              help="Ligand SMILES (repeat for multiple ligands)")

    # Direct FASTA input
    parser.add_argument("--fasta", default=None,
                        help="Pre-formatted Chai-1 FASTA input file "
                             "(use instead of --protein/--rna/--dna/--ligand)")

    # Output
    parser.add_argument("--out", required=True, help="Output directory")

    # Inference options
    infer_group = parser.add_argument_group("Inference options")
    infer_group.add_argument("--num-samples", type=int, default=5,
                             help="Number of structure samples (default: 5)")
    infer_group.add_argument("--num-recycles", type=int, default=3,
                             help="Trunk recycling iterations (default: 3)")
    infer_group.add_argument("--num-diffn-steps", type=int, default=200,
                             help="Diffusion timesteps (default: 200)")
    infer_group.add_argument("--seed", type=int, default=None,
                             help="Random seed for reproducibility")
    infer_group.add_argument("--device", default=None,
                             help="Torch device (default: cuda:0)")
    infer_group.add_argument("--low-memory", action="store_true", default=True,
                             help="Offload tensors to CPU between operations (default: on)")

    # MSA / templates
    msa_group = parser.add_argument_group("MSA and templates")
    msa_group.add_argument("--use-msa", action="store_true",
                           help="Use ColabFold MMseqs2 server for MSA")
    msa_group.add_argument("--msa-server-url", default="https://api.colabfold.com",
                           help="MSA server URL (default: ColabFold)")
    msa_group.add_argument("--msa-dir", default=None,
                           help="Path to directory with precomputed aligned.pqt MSA files")
    msa_group.add_argument("--use-templates", action="store_true",
                           help="Fetch PDB templates from server")
    msa_group.add_argument("--no-esm", action="store_true",
                           help="Disable ESM embeddings")

    # Reporting
    parser.add_argument("--report", action="store_true",
                        help="Print ranked confidence table after prediction")

    args = parser.parse_args()

    # Validate inputs
    if args.fasta and (args.protein or args.rna or args.dna or args.ligand):
        parser.error("Use either --fasta or entity flags (--protein/--rna/etc.), not both.")
    if not args.fasta and not (args.protein or args.rna or args.dna or args.ligand):
        parser.error("Provide at least one entity: --protein, --rna, --dna, --ligand, or --fasta.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine FASTA file path
    if args.fasta:
        fasta_path = Path(args.fasta)
        if not fasta_path.exists():
            print(f"ERROR: FASTA file not found: {fasta_path}", file=sys.stderr)
            sys.exit(1)
    else:
        fasta_content = build_fasta(args.protein, args.rna, args.dna, args.ligand, {})
        fasta_path = out_dir / "input.fasta"
        fasta_path.write_text(fasta_content)
        print(f"Input FASTA written to {fasta_path}")
        print(f"Entities: {len(args.protein)} protein, {len(args.rna)} RNA, "
              f"{len(args.dna)} DNA, {len(args.ligand)} ligand")

    # Run inference
    try:
        from chai_lab.chai1 import run_inference
    except ImportError:
        print("ERROR: chai_lab not installed. Run: pip install chai_lab==0.6.1",
              file=sys.stderr)
        sys.exit(1)

    run_kwargs = {
        "fasta_file": fasta_path,
        "output_dir": out_dir,
        "num_trunk_recycles": args.num_recycles,
        "num_diffn_timesteps": args.num_diffn_steps,
        "num_diffn_samples": args.num_samples,
        "low_memory": args.low_memory,
        "use_esm_embeddings": not args.no_esm,
        "use_msa_server": args.use_msa,
        "msa_server_url": args.msa_server_url,
        "use_templates_server": args.use_templates,
    }
    if args.seed is not None:
        run_kwargs["seed"] = args.seed
    if args.device:
        run_kwargs["device"] = args.device
    if args.msa_dir:
        run_kwargs["msa_directory"] = Path(args.msa_dir)

    print(f"Running Chai-1: {args.num_samples} samples, "
          f"{args.num_recycles} recycles, {args.num_diffn_steps} diffusion steps ...")
    candidates = run_inference(**run_kwargs)

    # Print results
    print(f"\nOutput structures ({len(candidates.cif_paths)} samples):")
    for i, (cif, ranking) in enumerate(zip(candidates.cif_paths, candidates.ranking_data)):
        aggregate = ranking.aggregate_score.item()
        ptm = ranking.ptm_scores.complex_ptm.item()
        iptm = ranking.ptm_scores.interface_ptm.item()
        plddt = candidates.plddt[i].mean().item()
        print(f"  [{i}] {cif.name}  aggregate={aggregate:.3f}  "
              f"ptm={ptm:.3f}  iptm={iptm:.3f}  plddt={plddt:.1f}")

    if args.report:
        print_report(candidates)

    # Identify best structure
    best_idx = max(range(len(candidates.ranking_data)),
                   key=lambda i: candidates.ranking_data[i].aggregate_score.item())
    best_cif = candidates.cif_paths[best_idx]
    best_score = candidates.ranking_data[best_idx].aggregate_score.item()
    print(f"\nBest structure: {best_cif}  (aggregate_score={best_score:.3f})")


if __name__ == "__main__":
    main()
