#!/usr/bin/env python3
"""
Run DiffDock protein-ligand docking and parse results.

Usage:
    # Single protein + SMILES
    python dock.py --protein protein.pdb --ligand "CC(=O)Nc1ccc(O)cc1" --out results/

    # Single protein + SDF file
    python dock.py --protein protein.pdb --ligand ligand.sdf --out results/

    # From protein sequence (ESMFold folds it)
    python dock.py --protein-seq "MVHLT..." --ligand "CC(=O)Nc1ccc(O)cc1" --out results/

    # Batch from CSV
    python dock.py --csv complexes.csv --out results/

    # More poses, more denoising steps
    python dock.py --protein protein.pdb --ligand "SMILES" --out results/ \
      --num-poses 20 --steps 40

    # Fast screening mode
    python dock.py --protein protein.pdb --ligand "SMILES" --out results/ \
      --num-poses 5 --steps 5

    # Show ranked results table after docking
    python dock.py --protein protein.pdb --ligand "SMILES" --out results/ --report

Notes:
    - Requires a local DiffDock installation. Set DIFFDOCK_DIR to its path,
      or run from within the DiffDock repository directory.
    - Ligands are specified as SMILES strings or paths to SDF/mol2/pdb files.
    - Confidence score is NOT binding affinity. It predicts pose accuracy (RMSD).
      Threshold guidance: > 0 = high, -1.5 to 0 = moderate, < -1.5 = low.
    - GPU is strongly recommended (~2-5 sec/pose vs ~30-60 sec on CPU).
    - First run precomputes SO(2)/SO(3) caches (~2 min); subsequent runs are faster.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


def find_diffdock_dir() -> Path:
    """Find the DiffDock installation directory."""
    env_dir = os.environ.get("DIFFDOCK_DIR")
    if env_dir:
        return Path(env_dir)
    if Path("inference.py").exists():
        return Path(".")
    raise RuntimeError(
        "Cannot find DiffDock. Set DIFFDOCK_DIR environment variable to "
        "the path of the DiffDock repository, or run from within it."
    )


def run_diffdock(diffdock_dir: Path, cmd_args: list[str]) -> None:
    """Run DiffDock inference via subprocess."""
    cmd = [sys.executable, "-m", "inference"] + cmd_args
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=diffdock_dir)
    if result.returncode != 0:
        print(f"ERROR: DiffDock exited with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)


def parse_results(complex_dir: Path) -> list[dict]:
    """Parse all ranked poses from a DiffDock output directory."""
    poses = []
    if not complex_dir.exists():
        return poses
    for fname in complex_dir.iterdir():
        if not fname.suffix == ".sdf":
            continue
        m = re.search(r"rank(\d+)_confidence(-?\d+\.?\d*)", fname.name)
        if not m:
            continue
        poses.append({
            "rank": int(m.group(1)),
            "confidence": float(m.group(2)),
            "path": fname,
        })
    return sorted(poses, key=lambda x: x["confidence"], reverse=True)


def print_report(complex_name: str, poses: list[dict]) -> None:
    """Print a ranked table of poses with confidence scores."""
    if not poses:
        print(f"No poses found for {complex_name}.")
        return

    print(f"\n{'Rank':>4}  {'Confidence':>10}  {'Interpretation':>14}  File")
    print("-" * 70)
    for p in poses:
        c = p["confidence"]
        if c > 0:
            interp = "high"
        elif c > -1.5:
            interp = "moderate"
        else:
            interp = "low"
        print(f"{p['rank']:>4}  {c:>10.3f}  {interp:>14}  {p['path'].name}")

    best = poses[0]
    print(f"\nBest pose: {best['path']}  (confidence={best['confidence']:.3f})")


def main():
    parser = argparse.ArgumentParser(
        description="Run DiffDock protein-ligand docking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input options
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--protein", metavar="PDB",
                             help="Protein PDB file path")
    input_group.add_argument("--protein-seq", metavar="SEQUENCE",
                             help="Protein amino acid sequence (folded with ESMFold)")

    parser.add_argument("--ligand", default=None,
                        metavar="SMILES_OR_FILE",
                        help="Ligand as SMILES string or path to SDF/mol2 file")
    parser.add_argument("--csv", default=None, metavar="FILE",
                        help="CSV file for batch docking "
                             "(columns: complex_name, protein_path, "
                             "ligand_description, protein_sequence)")
    parser.add_argument("--out", required=True, metavar="DIR",
                        help="Output directory for results")
    parser.add_argument("--name", default="complex_0",
                        help="Complex name (output subdirectory, default: complex_0)")

    # Inference settings
    parser.add_argument("--num-poses", type=int, default=10,
                        help="Number of poses to generate (default: 10)")
    parser.add_argument("--steps", type=int, default=20,
                        help="Denoising steps (default: 20; fewer=faster)")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="GPU batch size (default: 10; reduce if OOM)")

    # Output options
    parser.add_argument("--report", action="store_true",
                        help="Print ranked results table after docking")
    parser.add_argument("--save-trajectory", action="store_true",
                        help="Save reverse-diffusion trajectory PDB")
    parser.add_argument("--confidence-threshold", type=float, default=None,
                        help="Print warning if best confidence is below this value")

    args = parser.parse_args()

    # Validate inputs
    if args.csv is None and args.ligand is None:
        parser.error("Provide --ligand (with --protein or --protein-seq) or --csv.")
    if args.csv is None and args.protein is None and args.protein_seq is None:
        parser.error("Provide --protein or --protein-seq (or use --csv for batch).")

    # Find DiffDock
    try:
        diffdock_dir = find_diffdock_dir()
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build DiffDock arguments
    dd_args = [
        "--config", "default_inference_args.yaml",
        "--out_dir", str(out_dir),
        "--samples_per_complex", str(args.num_poses),
        "--inference_steps", str(args.steps),
        "--batch_size", str(args.batch_size),
    ]

    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.exists():
            print(f"ERROR: CSV file not found: {csv_path}", file=sys.stderr)
            sys.exit(1)
        dd_args += ["--protein_ligand_csv", str(csv_path)]
    else:
        dd_args += [
            "--complex_name", args.name,
            "--ligand_description", args.ligand,
        ]
        if args.protein:
            pdb_path = Path(args.protein)
            if not pdb_path.exists():
                print(f"ERROR: PDB file not found: {pdb_path}", file=sys.stderr)
                sys.exit(1)
            dd_args += ["--protein_path", str(pdb_path)]
        else:
            dd_args += ["--protein_sequence", args.protein_seq]

    if args.save_trajectory:
        dd_args.append("--save_visualisation")

    # Run DiffDock
    run_diffdock(diffdock_dir, dd_args)

    # Parse and report results
    if args.csv:
        # Batch mode: report all complexes
        complex_dirs = [d for d in out_dir.iterdir() if d.is_dir()]
        for cdir in sorted(complex_dirs):
            poses = parse_results(cdir)
            if args.report:
                print_report(cdir.name, poses)
            elif poses:
                best = poses[0]
                print(f"{cdir.name}: {len(poses)} poses, "
                      f"best confidence={best['confidence']:.3f}  {best['path'].name}")
    else:
        complex_dir = out_dir / args.name
        poses = parse_results(complex_dir)

        if not poses:
            print(f"WARNING: No output poses found in {complex_dir}", file=sys.stderr)
        else:
            if args.report:
                print_report(args.name, poses)
            else:
                best = poses[0]
                print(f"\n{len(poses)} poses generated → {complex_dir}/")
                print(f"Best: rank{best['rank']}  confidence={best['confidence']:.3f}  "
                      f"{best['path'].name}")

            if args.confidence_threshold is not None:
                best_conf = poses[0]["confidence"]
                if best_conf < args.confidence_threshold:
                    print(f"WARNING: Best confidence ({best_conf:.3f}) is below "
                          f"threshold ({args.confidence_threshold:.3f}). "
                          f"Inspect poses carefully.")


if __name__ == "__main__":
    main()
