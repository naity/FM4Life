#!/usr/bin/env python3
"""
Fetch protein structures from the AlphaFold Database (AFDB) by UniProt ID.
Downloads PDB and PAE JSON files for each protein.

Usage:
    # Fetch one or more UniProt IDs
    python fetch_afdb.py P00533 P38398 Q9Y6K9 --output-dir structures/

    # Fetch from a text file (one UniProt ID per line)
    python fetch_afdb.py --from-file uniprot_ids.txt --output-dir structures/

    # Fetch only PDB, no PAE
    python fetch_afdb.py P00533 --output-dir structures/ --no-pae

    # Print metadata without downloading
    python fetch_afdb.py P00533 --info-only
"""

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("Install requests: pip install requests")
    sys.exit(1)

AFDB_API = "https://alphafold.ebi.ac.uk/api/prediction"
UNIPROT_API = "https://rest.uniprot.org/uniprotkb/search"


def fetch_metadata(uniprot_id: str) -> dict | None:
    """Get AlphaFold prediction metadata for a UniProt accession."""
    url = f"{AFDB_API}/{uniprot_id}"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 404:
            print(f"  WARNING: {uniprot_id} not found in AFDB")
            return None
        r.raise_for_status()
        data = r.json()
        return data[0] if data else None
    except requests.RequestException as e:
        print(f"  ERROR fetching {uniprot_id}: {e}")
        return None


def download_file(url: str, path: Path) -> bool:
    """Download a file from URL to path. Returns True on success."""
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
        return True
    except requests.RequestException as e:
        print(f"  ERROR downloading {url}: {e}")
        return False


def fetch_protein(uniprot_id: str, output_dir: Path, download_pae: bool = True, info_only: bool = False):
    """Fetch one protein. Returns metadata dict or None."""
    meta = fetch_metadata(uniprot_id)
    if meta is None:
        return None

    mean_plddt = meta.get("globalMetricValue", "N/A")
    model_date = meta.get("modelCreatedDate", "N/A")
    organism = meta.get("organismScientificName", "N/A")
    seq_len = meta.get("uniprotEnd", "N/A")

    print(f"  {uniprot_id}  pLDDT={mean_plddt}  len={seq_len}  organism={organism}  model={model_date}")

    if info_only:
        return meta

    output_dir.mkdir(parents=True, exist_ok=True)

    # Download PDB
    pdb_path = output_dir / f"{uniprot_id}.pdb"
    if not pdb_path.exists():
        ok = download_file(meta["pdbUrl"], pdb_path)
        if ok:
            print(f"    Saved PDB: {pdb_path}")
    else:
        print(f"    PDB exists: {pdb_path}")

    # Download PAE JSON
    if download_pae and (pae_url := meta.get("paeDocUrl")):
        pae_path = output_dir / f"{uniprot_id}_pae.json"
        if not pae_path.exists():
            ok = download_file(pae_url, pae_path)
            if ok:
                print(f"    Saved PAE: {pae_path}")
        else:
            print(f"    PAE exists: {pae_path}")

    return meta


def find_uniprot_ids(query: str, organism: str = "human", max_results: int = 5) -> list[str]:
    """Look up UniProt IDs by gene/protein name."""
    params = {
        "query": f"{query} AND organism_name:{organism} AND reviewed:true",
        "format": "json",
        "fields": "accession,protein_name,gene_names,length",
        "size": max_results,
    }
    r = requests.get(UNIPROT_API, params=params, timeout=30)
    r.raise_for_status()
    results = r.json().get("results", [])
    ids = []
    for e in results:
        acc = e["primaryAccession"]
        name = e.get("proteinDescription", {}).get("recommendedName", {}).get("fullName", {}).get("value", "")
        gene = e.get("genes", [{}])[0].get("geneName", {}).get("value", "") if e.get("genes") else ""
        length = e.get("sequence", {}).get("length", "?")
        print(f"  {acc}  {gene:10s}  {name[:50]}  len={length}")
        ids.append(acc)
    return ids


def main():
    parser = argparse.ArgumentParser(
        description="Fetch AlphaFold structures from AFDB by UniProt ID",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("uniprot_ids", nargs="*", help="UniProt accession IDs (e.g. P00533)")
    parser.add_argument("--from-file", default=None,
                        help="Text file with one UniProt ID per line")
    parser.add_argument("--output-dir", "-o", default="structures",
                        help="Directory to save PDB and PAE files (default: structures/)")
    parser.add_argument("--no-pae", action="store_true",
                        help="Skip downloading PAE JSON files")
    parser.add_argument("--info-only", action="store_true",
                        help="Print metadata without downloading files")
    parser.add_argument("--lookup", default=None, metavar="GENE_OR_PROTEIN",
                        help="Look up UniProt IDs by gene/protein name instead of fetching")
    parser.add_argument("--organism", default="human",
                        help="Organism for --lookup (default: human)")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Seconds between API requests (default: 0.5)")
    args = parser.parse_args()

    if args.lookup:
        print(f"Searching UniProt for: '{args.lookup}' in {args.organism}")
        find_uniprot_ids(args.lookup, args.organism)
        return

    # Collect IDs
    ids = list(args.uniprot_ids)
    if args.from_file:
        ids += [line.strip() for line in Path(args.from_file).read_text().splitlines()
                if line.strip() and not line.startswith("#")]

    if not ids:
        parser.error("Provide UniProt IDs as arguments or via --from-file. Use --lookup to search by name.")

    print(f"Fetching {len(ids)} protein(s) → {args.output_dir}/")
    output_dir = Path(args.output_dir)

    ok, failed = 0, []
    for i, uid in enumerate(ids):
        print(f"[{i+1}/{len(ids)}] {uid}")
        result = fetch_protein(
            uid,
            output_dir,
            download_pae=not args.no_pae,
            info_only=args.info_only,
        )
        if result:
            ok += 1
        else:
            failed.append(uid)

        if i < len(ids) - 1:
            time.sleep(args.delay)

    print(f"\nDone: {ok}/{len(ids)} succeeded")
    if failed:
        print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
