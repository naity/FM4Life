#!/usr/bin/env python3
"""
Build Boltz-2 input YAML from sequences and molecular components.

Usage:
    # Single protein (auto-MSA via server)
    python build_input.py --name my_protein --protein MKTAYIAKQRQISFVK

    # Protein + ATP cofactor + Mg2+ ion
    python build_input.py --name kinase \
      --protein MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGD \
      --ligand-ccd ATP --ligand-ccd MG

    # Protein + SMILES ligand with affinity prediction
    python build_input.py --name drug_screen \
      --protein MKTAYIAKQRQISFVK \
      --ligand-smiles "CC(=O)Nc1ccc(O)cc1" \
      --affinity B

    # With pocket constraint (residues 45, 67, 89 contact ligand B)
    python build_input.py --name guided \
      --protein MKTAYIAKQRQISFVK \
      --ligand-smiles "CC(=O)Nc1ccc(O)cc1" \
      --pocket B --pocket-contacts "A:45,A:67,A:89"

    # Homomeric trimer
    python build_input.py --name homotrimer \
      --protein MKTAYIAKQRQISFVK --copies 3

    # Heterodimer
    python build_input.py --name dimer \
      --protein MKTAYIAKQRQISFVK \
      --protein AGLIVHSPQWFYK

    # Cyclic peptide
    python build_input.py --name cyclic \
      --protein QLEDSEVEAVAKG --cyclic

    # Protein + RNA
    python build_input.py --name rnabp \
      --protein MKTAYIAKQRQISFVK \
      --rna GCGAUUCGCAGC

    # From FASTA (auto-detects protein/RNA/DNA)
    python build_input.py --name complex --from-fasta sequences.fasta \
      --ligand-ccd ATP

    # Post-translational modification (phosphoserine at position 5)
    python build_input.py --name phosphoprotein \
      --protein MKTAYSIKQRQ --ptm "SEP:5"

    # Summarize an existing YAML
    python build_input.py --info input.yaml

    # Summarize an output directory
    python build_input.py --report predictions/my_job/
"""

import argparse
import json
import string
import sys
from pathlib import Path

import yaml


_CHAIN_IDS = list(string.ascii_uppercase) + [
    f"{a}{b}" for a in string.ascii_uppercase for b in string.ascii_uppercase
]


def _next_chain(used: list[str]) -> str:
    for c in _CHAIN_IDS:
        if c not in used:
            return c
    raise ValueError("Ran out of chain IDs")


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    """Parse FASTA. Returns list of (header_name, sequence)."""
    entries, name, seq_lines = [], None, []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith(">"):
            if name:
                entries.append((name, "".join(seq_lines)))
            name = line[1:].split()[0]
            seq_lines = []
        elif line:
            seq_lines.append(line)
    if name:
        entries.append((name, "".join(seq_lines)))
    return entries


def detect_molecule_type(seq: str) -> str:
    """Heuristic: detect protein/RNA/DNA from sequence characters."""
    chars = set(seq.upper())
    if chars <= {"A", "C", "G", "U"}:
        return "rna"
    if chars <= {"A", "C", "G", "T"}:
        return "dna"
    return "protein"


def build_input(
    name: str,
    proteins: list[str] | None = None,
    protein_copies: int = 1,
    cyclic: bool = False,
    protein_msas: list[str | None] | None = None,
    rnas: list[str] | None = None,
    dnas: list[str] | None = None,
    ligand_ccds: list[str] | None = None,
    ligand_smiles: list[str] | None = None,
    ptms: list[str] | None = None,
    affinity_binder: str | None = None,
    pocket_binder: str | None = None,
    pocket_contacts: list[tuple[str, int]] | None = None,
    pocket_max_distance: float = 6.0,
) -> dict:
    """
    Build a Boltz-2 YAML input dict.

    Args:
        name: Job name.
        proteins: List of protein sequences.
        protein_copies: Homomeric copies of the first protein (if only one protein given).
        cyclic: Apply cyclic topology to first protein.
        protein_msas: MSA paths corresponding to each protein (None = omit field).
        rnas: List of RNA sequences.
        dnas: List of DNA sequences.
        ligand_ccds: List of CCD codes (one entity per code).
        ligand_smiles: List of SMILES strings.
        ptms: List of "CCD_CODE:POSITION" strings applied to first protein.
        affinity_binder: Chain ID of the ligand to predict affinity for.
        pocket_binder: Chain ID of ligand for pocket constraint.
        pocket_contacts: List of (chain_id, residue_position) pairs (1-indexed).
        pocket_max_distance: Distance threshold in Å (default 6.0).

    Returns:
        Dict ready for yaml.dump().
    """
    proteins = proteins or []
    protein_msas = protein_msas or [None] * len(proteins)
    rnas = rnas or []
    dnas = dnas or []
    ligand_ccds = ligand_ccds or []
    ligand_smiles = ligand_smiles or []
    ptms = ptms or []
    pocket_contacts = pocket_contacts or []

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
        else:
            chain_ids = _next_chain(used_chains)
            used_chains.append(chain_ids)

        entry: dict = {
            "id": chain_ids,
            "sequence": seq.upper(),
        }

        msa = protein_msas[i] if i < len(protein_msas) else None
        if msa:
            entry["msa"] = msa

        if i == 0 and cyclic:
            entry["cyclic"] = True

        sequences.append({"protein": entry})

    # --- RNA ---
    for seq in rnas:
        c = _next_chain(used_chains)
        used_chains.append(c)
        sequences.append({"rna": {"id": c, "sequence": seq.upper()}})

    # --- DNA ---
    for seq in dnas:
        c = _next_chain(used_chains)
        used_chains.append(c)
        sequences.append({"dna": {"id": c, "sequence": seq.upper()}})

    # --- Ligands (CCD) ---
    for ccd in ligand_ccds:
        c = _next_chain(used_chains)
        used_chains.append(c)
        sequences.append({"ligand": {"id": c, "ccd": ccd.upper()}})

    # --- Ligands (SMILES) ---
    for smiles in ligand_smiles:
        c = _next_chain(used_chains)
        used_chains.append(c)
        sequences.append({"ligand": {"id": c, "smiles": smiles}})

    data: dict = {"version": 1, "sequences": sequences}

    # --- PTMs ---
    if ptms:
        mods = []
        for ptm_str in ptms:
            parts = ptm_str.split(":")
            if len(parts) != 2:
                print(f"WARNING: Invalid PTM '{ptm_str}', expected CCD:POSITION. Skipping.", file=sys.stderr)
                continue
            ccd_code, pos_str = parts
            try:
                pos = int(pos_str)
            except ValueError:
                print(f"WARNING: Invalid position '{pos_str}' in PTM '{ptm_str}'. Skipping.", file=sys.stderr)
                continue
            mods.append({"index": pos, "ccd": ccd_code.upper()})
        if mods:
            data["modifications"] = mods

    # --- Constraints ---
    constraints = []
    if pocket_binder and pocket_contacts:
        constraints.append({
            "pocket": {
                "binder": pocket_binder,
                "contacts": [[chain, pos] for chain, pos in pocket_contacts],
                "max_distance": pocket_max_distance,
            }
        })
    if constraints:
        data["constraints"] = constraints

    # --- Properties ---
    if affinity_binder:
        data["properties"] = [{"affinity": {"binder": affinity_binder}}]

    return data


def print_yaml_summary(data: dict) -> None:
    """Print a human-readable summary of a Boltz-2 YAML input dict."""
    print(f"Version : {data.get('version', 1)}")
    chains = []
    print("\nSequences:")
    for entry in data.get("sequences", []):
        for entity_type, entity in entry.items():
            chain_id = entity.get("id", "?")
            if entity_type == "protein":
                seq = entity.get("sequence", "")
                cyc = " [cyclic]" if entity.get("cyclic") else ""
                msa = f"  msa={entity['msa']}" if "msa" in entity else ""
                print(f"  [{chain_id}] protein  len={len(seq)}{cyc}{msa}")
            elif entity_type == "rna":
                print(f"  [{chain_id}] RNA      len={len(entity.get('sequence', ''))}")
            elif entity_type == "dna":
                print(f"  [{chain_id}] DNA      len={len(entity.get('sequence', ''))}")
            elif entity_type == "ligand":
                if "ccd" in entity:
                    print(f"  [{chain_id}] ligand   ccd={entity['ccd']}")
                else:
                    sm = entity.get("smiles", "")
                    print(f"  [{chain_id}] ligand   smiles={sm[:50]}{'...' if len(sm) > 50 else ''}")
            if isinstance(chain_id, list):
                chains.extend(chain_id)
            else:
                chains.append(chain_id)

    if data.get("modifications"):
        print(f"\nModifications: {data['modifications']}")
    if data.get("constraints"):
        print(f"\nConstraints:")
        for c in data["constraints"]:
            print(f"  {c}")
    if data.get("properties"):
        print(f"\nProperties: {data['properties']}")


def print_output_report(pred_dir: Path) -> None:
    """Print a summary of a Boltz-2 output prediction directory."""
    try:
        import numpy as np
    except ImportError:
        np = None

    job_name = pred_dir.name
    conf_files = sorted(pred_dir.glob(f"confidence_{job_name}_model_*.json"))
    aff_file = pred_dir / f"affinity_{job_name}.json"

    if not conf_files:
        print(f"No confidence files found in {pred_dir}")
        return

    print(f"Job: {job_name}")
    print(f"Samples found: {len(conf_files)}")
    print()

    best_score, best_data = -1, None
    for cf in conf_files:
        with open(cf) as f:
            c = json.load(f)
        sample = cf.stem.split("_model_")[-1]
        score = c["confidence_score"]
        marker = ""
        if score > best_score:
            best_score = score
            best_data = c
            marker = " ← best"
        print(f"  model_{sample}: score={score:.3f}  ipTM={c['iptm']:.3f}  "
              f"pLDDT={c['complex_plddt']:.1f}{marker}")

    if best_data:
        print(f"\nBest sample:")
        print(f"  confidence_score : {best_data['confidence_score']:.3f}")
        print(f"  ipTM             : {best_data['iptm']:.3f}")
        print(f"  pTM              : {best_data['ptm']:.3f}")
        print(f"  complex_pLDDT   : {best_data['complex_plddt']:.1f}")
        print(f"  complex_iPLDDT  : {best_data.get('complex_iplddt', 'N/A')}")
        if best_data.get("pair_chains_iptm"):
            print(f"  pair ipTM:")
            for pair, val in best_data["pair_chains_iptm"].items():
                print(f"    {pair}: {val:.3f}")

    if aff_file.exists():
        with open(aff_file) as f:
            aff = json.load(f)
        log_ic50 = aff["affinity_pred_value"]
        ic50_nM = 10 ** log_ic50 * 1000
        dG = (6 - log_ic50) * 1.364
        print(f"\nAffinity prediction:")
        print(f"  Binder probability : {aff['affinity_probability_binary']:.3f}")
        print(f"  log10(IC50 μM)     : {log_ic50:.3f}")
        print(f"  IC50               : {ic50_nM:.1f} nM")
        print(f"  ΔG                 : {dG:.2f} kcal/mol")


def main():
    parser = argparse.ArgumentParser(
        description="Build Boltz-2 input YAML",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--name", default="complex",
                        help="Job name (default: complex)")
    parser.add_argument("--protein", dest="proteins", action="append", default=[],
                        metavar="SEQ",
                        help="Protein sequence (use multiple times for hetero-complexes)")
    parser.add_argument("--copies", type=int, default=1,
                        help="Homomeric copies of the first protein")
    parser.add_argument("--cyclic", action="store_true",
                        help="Mark first protein as cyclic")
    parser.add_argument("--msa", dest="msas", action="append", default=[],
                        metavar="PATH",
                        help="MSA file path for each protein (in order)")
    parser.add_argument("--rna", dest="rnas", action="append", default=[],
                        metavar="SEQ")
    parser.add_argument("--dna", dest="dnas", action="append", default=[],
                        metavar="SEQ")
    parser.add_argument("--ligand-ccd", dest="ligand_ccds", action="append", default=[],
                        metavar="CODE",
                        help="CCD code (e.g. ATP, MG)")
    parser.add_argument("--ligand-smiles", dest="ligand_smiles", action="append", default=[],
                        metavar="SMILES")
    parser.add_argument("--ptm", dest="ptms", action="append", default=[],
                        metavar="CCD:POSITION",
                        help="PTM for first protein, e.g. SEP:5")
    parser.add_argument("--affinity", metavar="CHAIN_ID",
                        help="Chain ID of ligand for affinity prediction")
    parser.add_argument("--pocket", metavar="CHAIN_ID",
                        help="Chain ID of ligand for pocket constraint")
    parser.add_argument("--pocket-contacts", metavar="A:45,A:67,...",
                        help="Comma-separated chain:position pairs for pocket contacts")
    parser.add_argument("--pocket-distance", type=float, default=6.0,
                        help="Pocket max_distance in Å (default 6.0)")
    parser.add_argument("--from-fasta", metavar="FILE",
                        help="Load sequences from FASTA (auto-detects protein/RNA/DNA)")
    parser.add_argument("--output", "-o", metavar="FILE",
                        help="Output YAML file (default: <name>.yaml)")
    parser.add_argument("--info", metavar="YAML_FILE",
                        help="Print summary of an existing YAML input file and exit")
    parser.add_argument("--report", metavar="PRED_DIR",
                        help="Print summary of an existing prediction directory and exit")
    args = parser.parse_args()

    # --info mode
    if args.info:
        with open(args.info) as f:
            data = yaml.safe_load(f)
        print_yaml_summary(data)
        return

    # --report mode
    if args.report:
        print_output_report(Path(args.report))
        return

    # --from-fasta
    if args.from_fasta:
        entries = parse_fasta(Path(args.from_fasta))
        for entry_name, seq in entries:
            mol_type = detect_molecule_type(seq)
            if mol_type == "rna":
                args.rnas.append(seq)
                print(f"  {entry_name}: RNA (len={len(seq)})")
            elif mol_type == "dna":
                args.dnas.append(seq)
                print(f"  {entry_name}: DNA (len={len(seq)})")
            else:
                args.proteins.append(seq)
                print(f"  {entry_name}: protein (len={len(seq)})")

    if not any([args.proteins, args.rnas, args.dnas, args.ligand_ccds, args.ligand_smiles]):
        parser.error("No sequences or ligands provided.")

    # Parse pocket contacts
    pocket_contacts = []
    if args.pocket_contacts:
        for pair in args.pocket_contacts.split(","):
            pair = pair.strip()
            if ":" not in pair:
                print(f"WARNING: Invalid pocket contact '{pair}', expected CHAIN:POSITION. Skipping.", file=sys.stderr)
                continue
            chain, pos_str = pair.split(":", 1)
            try:
                pocket_contacts.append((chain.strip(), int(pos_str.strip())))
            except ValueError:
                print(f"WARNING: Invalid position in '{pair}'. Skipping.", file=sys.stderr)

    # Pad MSA list to match protein count
    msas = args.msas + [None] * max(0, len(args.proteins) - len(args.msas))

    data = build_input(
        name=args.name,
        proteins=args.proteins,
        protein_copies=args.copies,
        cyclic=args.cyclic,
        protein_msas=msas,
        rnas=args.rnas,
        dnas=args.dnas,
        ligand_ccds=args.ligand_ccds,
        ligand_smiles=args.ligand_smiles,
        ptms=args.ptms,
        affinity_binder=args.affinity,
        pocket_binder=args.pocket,
        pocket_contacts=pocket_contacts,
        pocket_max_distance=args.pocket_distance,
    )

    print_yaml_summary(data)
    print()

    out_path = Path(args.output) if args.output else Path(f"{args.name}.yaml")
    with open(out_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"Written: {out_path}")
    print(f"\nRun with:  boltz predict {out_path} --use_msa_server")


if __name__ == "__main__":
    main()
