#!/usr/bin/env python3
"""
Design sequences for protein backbone structures with ProteinMPNN.

This is a convenience wrapper around protein_mpnn_run.py that handles
PDB parsing and chain assignment in a single step.

Usage:
    # Design chain A of a single PDB, 8 sequences at T=0.1
    python design.py input.pdb --chains A --num-seqs 8 --temp 0.1 --out results/

    # Design all chains (treat full structure as target)
    python design.py input.pdb --num-seqs 4 --out results/

    # Fix specific residues (e.g., active site H57, D102, S195)
    python design.py input.pdb --chains A --fixed-res "57 102 195" --out results/

    # Homooligomer: tie positions across all chains
    python design.py complex.pdb --chains "A B C" --tied-homooligomer --out results/

    # Score existing sequences from a FASTA
    python design.py input.pdb --chains A --score-fasta sequences.fasta --out results/

    # Exclude cysteines and methionines
    python design.py input.pdb --chains A --omit-AAs "C M" --out results/

    # Use soluble model weights
    python design.py input.pdb --chains A --use-soluble --out results/

Notes:
    - Requires a local ProteinMPNN installation. Set PROTEINMPNN_DIR to its path,
      or run this script from within the ProteinMPNN repository directory.
    - Chain IDs are case-sensitive (match those in the PDB file).
    - Temperature 0.1 is a good starting point; increase to 0.2–0.3 for more diversity.
    - Lower score = better sequence-structure compatibility.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def find_proteinmpnn_dir() -> Path:
    """Find the ProteinMPNN installation directory."""
    env_dir = os.environ.get("PROTEINMPNN_DIR")
    if env_dir:
        return Path(env_dir)
    # Try current directory
    if Path("protein_mpnn_run.py").exists():
        return Path(".")
    raise RuntimeError(
        "Cannot find ProteinMPNN. Set PROTEINMPNN_DIR environment variable to "
        "the path of the ProteinMPNN repository, or run from within it."
    )


def parse_pdb_chains(pdb_path: Path) -> list[str]:
    """Return list of unique chain IDs found in a PDB file."""
    chains = []
    seen = set()
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                chain = line[21]
                if chain not in seen and chain.strip():
                    seen.add(chain)
                    chains.append(chain)
    return chains


def run_parse_multiple_chains(pdb_path: Path, out_jsonl: Path, mpnn_dir: Path) -> None:
    """Run helper_scripts/parse_multiple_chains.py on a single PDB."""
    # Create a temporary directory containing just this PDB
    tmp_pdb_dir = out_jsonl.parent / "tmp_pdbs"
    tmp_pdb_dir.mkdir(exist_ok=True)
    import shutil
    shutil.copy(pdb_path, tmp_pdb_dir / pdb_path.name)

    script = mpnn_dir / "helper_scripts" / "parse_multiple_chains.py"
    cmd = [
        sys.executable, str(script),
        "--input_path", str(tmp_pdb_dir),
        "--output_path", str(out_jsonl),
    ]
    subprocess.run(cmd, check=True)


def make_chain_ids_jsonl(parsed_jsonl: Path, chains: list[str], out_path: Path,
                         mpnn_dir: Path) -> None:
    """Run assign_fixed_chains.py to designate which chains to design."""
    script = mpnn_dir / "helper_scripts" / "assign_fixed_chains.py"
    cmd = [
        sys.executable, str(script),
        "--input_path", str(parsed_jsonl),
        "--output_path", str(out_path),
        "--chain_list", " ".join(chains),
    ]
    subprocess.run(cmd, check=True)


def make_fixed_positions_jsonl(parsed_jsonl: Path, chain: str, positions: list[int],
                                out_path: Path, mpnn_dir: Path) -> None:
    """Run make_fixed_positions_dict.py to fix specific residue positions."""
    script = mpnn_dir / "helper_scripts" / "make_fixed_positions_dict.py"
    position_str = " ".join(str(p) for p in positions)
    cmd = [
        sys.executable, str(script),
        "--input_path", str(parsed_jsonl),
        "--output_path", str(out_path),
        "--chain_list", chain,
        "--position_list", position_str,
    ]
    subprocess.run(cmd, check=True)


def make_tied_positions_jsonl(parsed_jsonl: Path, out_path: Path, mpnn_dir: Path) -> None:
    """Run make_tied_positions_dict.py for homooligomer symmetry."""
    script = mpnn_dir / "helper_scripts" / "make_tied_positions_dict.py"
    cmd = [
        sys.executable, str(script),
        "--input_path", str(parsed_jsonl),
        "--output_path", str(out_path),
        "--homooligomer", "1",
    ]
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Design sequences for protein structures with ProteinMPNN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("pdb", help="Input PDB file")
    parser.add_argument("--chains", default=None,
                        help="Chains to design (space-separated, e.g. 'A B'). "
                             "Default: design all chains found in the PDB.")
    parser.add_argument("--num-seqs", type=int, default=8,
                        help="Sequences to generate per structure (default: 8)")
    parser.add_argument("--temp", default="0.1",
                        help="Sampling temperature(s), space-separated (default: 0.1). "
                             "Example: '0.1 0.2 0.3'")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--model", default="v_48_020",
                        choices=["v_48_002", "v_48_010", "v_48_020", "v_48_030"],
                        help="Model checkpoint (default: v_48_020)")
    parser.add_argument("--use-soluble", action="store_true",
                        help="Use soluble-only model weights")
    parser.add_argument("--ca-only", action="store_true",
                        help="Use CA-only backbone model (faster)")
    parser.add_argument("--fixed-res", default=None,
                        help="Space-separated residue positions to fix in the first "
                             "designed chain (e.g. '57 102 195')")
    parser.add_argument("--tied-homooligomer", action="store_true",
                        help="Tie positions across all chains (symmetric homooligomer)")
    parser.add_argument("--omit-AAs", default=None,
                        help="Amino acids to exclude, space-separated (e.g. 'C M')")
    parser.add_argument("--score-fasta", default=None,
                        help="FASTA file of sequences to score (no new sequences generated)")
    parser.add_argument("--save-probs", action="store_true",
                        help="Save per-position amino acid probability matrices")
    parser.add_argument("--backbone-noise", type=float, default=0.0,
                        help="Gaussian noise std for backbone augmentation (default: 0.0)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="GPU batch size (default: 1)")
    args = parser.parse_args()

    pdb_path = Path(args.pdb).resolve()
    if not pdb_path.exists():
        print(f"ERROR: PDB file not found: {pdb_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        mpnn_dir = find_proteinmpnn_dir()
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # Determine chains
    if args.chains:
        chains = args.chains.split()
    else:
        chains = parse_pdb_chains(pdb_path)
        print(f"Auto-detected chains: {chains}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Step 1: parse PDB to JSONL
        parsed_jsonl = tmp / "parsed.jsonl"
        print(f"Parsing {pdb_path.name} ...")
        run_parse_multiple_chains(pdb_path, parsed_jsonl, mpnn_dir)

        # Step 2: assign chains to design
        chain_ids_jsonl = tmp / "chain_ids.jsonl"
        make_chain_ids_jsonl(parsed_jsonl, chains, chain_ids_jsonl, mpnn_dir)

        # Build protein_mpnn_run.py command
        main_script = mpnn_dir / "protein_mpnn_run.py"
        cmd = [
            sys.executable, str(main_script),
            "--jsonl_path", str(parsed_jsonl),
            "--chain_id_jsonl", str(chain_ids_jsonl),
            "--num_seq_per_target", str(args.num_seqs),
            "--sampling_temp", args.temp,
            "--out_folder", str(out_dir),
            "--model_name", args.model,
            "--batch_size", str(args.batch_size),
            "--backbone_noise", str(args.backbone_noise),
            "--save_score", "1",  # always save scores
        ]

        if args.use_soluble:
            cmd.append("--use_soluble_model")
        if args.ca_only:
            cmd.append("--ca_only")
        if args.save_probs:
            cmd += ["--save_probs", "1"]
        if args.omit_AAs:
            cmd += ["--omit_AAs", args.omit_AAs]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]

        # Fixed positions
        if args.fixed_res:
            fixed_jsonl = tmp / "fixed.jsonl"
            positions = [int(x) for x in args.fixed_res.split()]
            make_fixed_positions_jsonl(parsed_jsonl, chains[0], positions,
                                       fixed_jsonl, mpnn_dir)
            cmd += ["--fixed_positions_jsonl", str(fixed_jsonl)]

        # Tied positions (homooligomer)
        if args.tied_homooligomer:
            tied_jsonl = tmp / "tied.jsonl"
            make_tied_positions_jsonl(parsed_jsonl, tied_jsonl, mpnn_dir)
            cmd += ["--tied_positions_jsonl", str(tied_jsonl)]

        # Score-only mode
        if args.score_fasta:
            fasta_path = Path(args.score_fasta)
            if not fasta_path.exists():
                print(f"ERROR: FASTA file not found: {fasta_path}", file=sys.stderr)
                sys.exit(1)
            cmd += ["--path_to_fasta", str(fasta_path), "--score_only", "1"]

        print(f"Running ProteinMPNN ...")
        subprocess.run(cmd, check=True)

    # Report outputs
    seq_dir = out_dir / "seqs"
    if seq_dir.exists():
        fasta_files = list(seq_dir.glob("*.fa"))
        if fasta_files:
            print(f"\nDesigned sequences: {seq_dir}/")
            for fa in fasta_files:
                # Count sequences
                seqs = [l for l in fa.read_text().splitlines() if l.startswith(">")]
                print(f"  {fa.name}: {len(seqs)} sequences")

    score_dir = out_dir / "scores"
    if score_dir.exists() and list(score_dir.glob("*.npz")):
        print(f"Scores: {score_dir}/")


if __name__ == "__main__":
    main()
