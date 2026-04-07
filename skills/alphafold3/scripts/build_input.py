#!/usr/bin/env python3
"""
Build AlphaFold 3 input JSON from sequences and molecular components.

Usage:
    # Single protein
    python build_input.py --name my_protein --protein MKTAYIAKQRQISFVK

    # Protein + ATP + magnesium
    python build_input.py --name kinase_atp \
      --protein MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGD \
      --ligand-ccd ATP MG \
      --seeds 1 2 3

    # Homomeric trimer
    python build_input.py --name homotrimer \
      --protein MKTAYIAKQRQISFVK --copies 3 \
      --seeds 1

    # Heterodimer (two different chains)
    python build_input.py --name heterodimer \
      --protein MKTAYIAKQRQISFVK \
      --protein AGLIVHSPQWFYK

    # Protein + RNA
    python build_input.py --name rnabp \
      --protein MKTAYIAKQRQISFVK \
      --rna GCGAUUCGCAGC

    # Protein + double-stranded DNA
    python build_input.py --name dnabp \
      --protein MKTAYIAKQRQISFVK \
      --dna GACCTCTGAGGT --dna-double-stranded

    # Protein + custom SMILES ligand
    python build_input.py --name drug_complex \
      --protein MKTAYIAKQRQISFVK \
      --ligand-smiles "CC(=O)Nc1ccc(O)cc1"

    # Post-translational modification (phosphoserine at position 5)
    python build_input.py --name phosphoprotein \
      --protein MKTAYSIKQRQ \
      --ptm SEP:5

    # From FASTA file (multiple sequences → chains)
    python build_input.py --name complex --from-fasta sequences.fasta

    # Read JSON and print summary
    python build_input.py --info input.json
"""

import argparse
import json
import string
import sys
from pathlib import Path


# Chain IDs in order: A, B, C, ...
_CHAIN_IDS = list(string.ascii_uppercase) + [
    f"{a}{b}" for a in string.ascii_uppercase for b in string.ascii_uppercase
]


def _next_chain(used: list[str]) -> str:
    for c in _CHAIN_IDS:
        if c not in used:
            return c
    raise ValueError("Ran out of chain IDs (>702 chains)")


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    """Parse FASTA file. Returns list of (name, sequence)."""
    entries = []
    name, seq_lines = None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if name is not None:
                entries.append((name, "".join(seq_lines)))
            name = line[1:].split()[0]
            seq_lines = []
        elif line:
            seq_lines.append(line)
    if name is not None:
        entries.append((name, "".join(seq_lines)))
    return entries


def looks_like_rna(seq: str) -> bool:
    return set(seq.upper()) <= {"A", "C", "G", "U"}


def looks_like_dna(seq: str) -> bool:
    return set(seq.upper()) <= {"A", "C", "G", "T"}


def build_input(
    name: str,
    proteins: list[str] | None = None,
    protein_copies: int = 1,
    rnas: list[str] | None = None,
    dnas: list[str] | None = None,
    dna_double_stranded: bool = False,
    ligand_ccds: list[str] | None = None,
    ligand_smiles: list[str] | None = None,
    ptms: list[str] | None = None,
    seeds: list[int] | None = None,
) -> dict:
    """
    Build an AF3 input JSON dict.

    Args:
        name: Job name.
        proteins: List of protein sequences (one entry per unique chain/homomer group).
        protein_copies: Number of copies for the first protein (homomeric complex).
                        Ignored if multiple proteins are given.
        rnas: List of RNA sequences.
        dnas: List of DNA sequences.
        dna_double_stranded: If True, each DNA entry gets two chain IDs (duplex).
        ligand_ccds: List of CCD codes (one per ligand entity).
        ligand_smiles: List of SMILES strings (one per ligand entity).
        ptms: List of "CCD_CODE:POSITION" strings, applied to first protein chain.
        seeds: List of integer model seeds (default: [1]).

    Returns:
        AF3 JSON dict (alphafold3 dialect, version 1).
    """
    seeds = seeds or [1]
    proteins = proteins or []
    rnas = rnas or []
    dnas = dnas or []
    ligand_ccds = ligand_ccds or []
    ligand_smiles = ligand_smiles or []
    ptms = ptms or []

    sequences = []
    used_chains: list[str] = []

    # --- Proteins ---
    for i, seq in enumerate(proteins):
        if i == 0 and protein_copies > 1:
            chain_ids = []
            for _ in range(protein_copies):
                c = _next_chain(used_chains)
                chain_ids.append(c)
                used_chains.append(c)
            chain_id = chain_ids  # list → homomeric
        else:
            chain_id = _next_chain(used_chains)
            used_chains.append(chain_id)

        protein_entry: dict = {"id": chain_id, "sequence": seq.upper()}

        # PTMs applied to this protein (only for first protein, i==0)
        if i == 0 and ptms:
            mods = []
            for ptm_str in ptms:
                parts = ptm_str.split(":")
                if len(parts) != 2:
                    print(f"WARNING: Invalid PTM format '{ptm_str}', expected CCD:POSITION. Skipping.", file=sys.stderr)
                    continue
                ccd_code, pos_str = parts
                try:
                    position = int(pos_str)
                except ValueError:
                    print(f"WARNING: Invalid position '{pos_str}' in PTM '{ptm_str}'. Skipping.", file=sys.stderr)
                    continue
                mods.append({"ptmType": ccd_code.upper(), "ptmPosition": position})
            if mods:
                protein_entry["modifications"] = mods

        sequences.append({"protein": protein_entry})

    # --- RNA ---
    for seq in rnas:
        chain_id = _next_chain(used_chains)
        used_chains.append(chain_id)
        sequences.append({
            "rna": {
                "id": chain_id,
                "sequence": seq.upper(),
            }
        })

    # --- DNA ---
    for seq in dnas:
        if dna_double_stranded:
            chain_ids = []
            for _ in range(2):
                c = _next_chain(used_chains)
                chain_ids.append(c)
                used_chains.append(c)
            sequences.append({
                "dna": {
                    "id": chain_ids,
                    "sequence": seq.upper(),
                }
            })
        else:
            chain_id = _next_chain(used_chains)
            used_chains.append(chain_id)
            sequences.append({
                "dna": {
                    "id": chain_id,
                    "sequence": seq.upper(),
                }
            })

    # --- Ligands (CCD) ---
    for ccd in ligand_ccds:
        chain_id = _next_chain(used_chains)
        used_chains.append(chain_id)
        sequences.append({
            "ligand": {
                "id": chain_id,
                "ccdCodes": [ccd.upper()],
            }
        })

    # --- Ligands (SMILES) ---
    for smiles in ligand_smiles:
        chain_id = _next_chain(used_chains)
        used_chains.append(chain_id)
        sequences.append({
            "ligand": {
                "id": chain_id,
                "smiles": smiles,
            }
        })

    return {
        "name": name,
        "modelSeeds": seeds,
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 1,
    }


def print_summary(data: dict) -> None:
    """Print a human-readable summary of an AF3 JSON input."""
    print(f"Name:    {data.get('name', '?')}")
    print(f"Seeds:   {data.get('modelSeeds', [])}")
    print(f"Total predictions: {len(data.get('modelSeeds', [])) * 5}")
    print()
    print("Chains:")
    for entry in data.get("sequences", []):
        for entity_type, entity in entry.items():
            chain_id = entity.get("id", "?")
            if entity_type == "protein":
                seq = entity.get("sequence", "")
                mods = entity.get("modifications", [])
                mod_str = f"  PTMs: {mods}" if mods else ""
                print(f"  [{chain_id}] protein  len={len(seq)}{mod_str}")
            elif entity_type == "rna":
                seq = entity.get("sequence", "")
                print(f"  [{chain_id}] RNA      len={len(seq)}")
            elif entity_type == "dna":
                seq = entity.get("sequence", "")
                print(f"  [{chain_id}] DNA      len={len(seq)}")
            elif entity_type == "ligand":
                if "ccdCodes" in entity:
                    print(f"  [{chain_id}] ligand   ccd={entity['ccdCodes']}")
                else:
                    smiles = entity.get("smiles", "")
                    print(f"  [{chain_id}] ligand   smiles={smiles[:40]}{'...' if len(smiles) > 40 else ''}")
    bonds = data.get("bondedAtomPairs", [])
    if bonds:
        print(f"\nCovalent bonds: {len(bonds)}")


def main():
    parser = argparse.ArgumentParser(
        description="Build AlphaFold 3 input JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--name", default="complex",
                        help="Job name (default: complex)")
    parser.add_argument("--protein", dest="proteins", action="append", default=[],
                        metavar="SEQ",
                        help="Protein sequence (use multiple times for hetero-complexes)")
    parser.add_argument("--copies", type=int, default=1,
                        help="Number of copies of the first protein (homomeric)")
    parser.add_argument("--rna", dest="rnas", action="append", default=[],
                        metavar="SEQ",
                        help="RNA sequence")
    parser.add_argument("--dna", dest="dnas", action="append", default=[],
                        metavar="SEQ",
                        help="DNA sequence (sense strand)")
    parser.add_argument("--dna-double-stranded", action="store_true",
                        help="Model DNA as double-stranded (two chain IDs per entry)")
    parser.add_argument("--ligand-ccd", dest="ligand_ccds", action="append", default=[],
                        metavar="CODE",
                        help="Ligand CCD code (e.g. ATP, MG). Use multiple times.")
    parser.add_argument("--ligand-smiles", dest="ligand_smiles", action="append", default=[],
                        metavar="SMILES",
                        help="Ligand SMILES string. Use multiple times.")
    parser.add_argument("--ptm", dest="ptms", action="append", default=[],
                        metavar="CCD:POSITION",
                        help="Post-translational modification (e.g. SEP:5). Applied to first protein.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1],
                        metavar="SEED",
                        help="Model seeds (default: 1)")
    parser.add_argument("--from-fasta", default=None, metavar="FILE",
                        help="Load sequences from FASTA (each entry becomes a chain; "
                             "auto-detects protein/RNA/DNA)")
    parser.add_argument("--output", "-o", default=None, metavar="FILE",
                        help="Output JSON file (default: <name>.json)")
    parser.add_argument("--info", default=None, metavar="FILE",
                        help="Print summary of an existing AF3 JSON file and exit")
    args = parser.parse_args()

    # --info mode: read and summarize existing JSON
    if args.info:
        with open(args.info) as f:
            data = json.load(f)
        print_summary(data)
        return

    # --from-fasta: auto-detect molecule types
    if args.from_fasta:
        entries = parse_fasta(Path(args.from_fasta))
        for entry_name, seq in entries:
            if looks_like_rna(seq):
                args.rnas.append(seq)
                print(f"  {entry_name}: detected RNA (len={len(seq)})")
            elif looks_like_dna(seq):
                args.dnas.append(seq)
                print(f"  {entry_name}: detected DNA (len={len(seq)})")
            else:
                args.proteins.append(seq)
                print(f"  {entry_name}: detected protein (len={len(seq)})")

    if not args.proteins and not args.rnas and not args.dnas and not args.ligand_ccds and not args.ligand_smiles:
        parser.error("No sequences or ligands provided. Use --protein, --rna, --dna, "
                     "--ligand-ccd, --ligand-smiles, or --from-fasta.")

    data = build_input(
        name=args.name,
        proteins=args.proteins,
        protein_copies=args.copies,
        rnas=args.rnas,
        dnas=args.dnas,
        dna_double_stranded=args.dna_double_stranded,
        ligand_ccds=args.ligand_ccds,
        ligand_smiles=args.ligand_smiles,
        ptms=args.ptms,
        seeds=args.seeds,
    )

    print_summary(data)
    print()

    out_path = Path(args.output) if args.output else Path(f"{args.name}.json")
    out_path.write_text(json.dumps(data, indent=2))
    print(f"Written: {out_path}")


if __name__ == "__main__":
    main()
