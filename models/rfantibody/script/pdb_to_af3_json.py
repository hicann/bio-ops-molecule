#!/usr/bin/env python3
"""Convert PDB chain sequences to AlphaFold 3 inference JSON files.

The script reads ATOM records from PDB files, extracts polymer sequences for
protein, DNA, and RNA chains, and writes AlphaFold 3 JSON input files.
Coordinates are not carried over; AlphaFold 3 inference JSON primarily needs
the polymer sequences and optional small-molecule declarations.
"""

from __future__ import annotations

import argparse
import json
import string
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Iterable


AF3_DIALECT = "alphafold3"
AF3_VERSION = 1


PROTEIN_RESIDUES = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    # Common modified residues that are usually represented by a parent residue.
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
    "HYP": "P",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "CSO": "C",
    "CSD": "C",
    "KCX": "K",
}

RNA_RESIDUES = {
    "A": "A",
    "C": "C",
    "G": "G",
    "U": "U",
    "RA": "A",
    "RC": "C",
    "RG": "G",
    "RU": "U",
    "ADE": "A",
    "CYT": "C",
    "GUA": "G",
    "URI": "U",
}

DNA_RESIDUES = {
    "DA": "A",
    "DC": "C",
    "DG": "G",
    "DT": "T",
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "ADE": "A",
    "CYT": "C",
    "GUA": "G",
    "THY": "T",
}

DEFAULT_SKIP_HETATM = {
    "HOH",
    "WAT",
    "DOD",
    "SO4",
    "PO4",
    "NA",
    "CL",
    "K",
    "MG",
    "CA",
    "ZN",
    "MN",
    "FE",
    "CU",
    "NI",
    "CO",
}


class PdbParseError(ValueError):
    """Raised when no usable polymers can be extracted from a PDB file."""


def residue_key(line: str) -> tuple[str, str, str]:
    return line[21].strip() or "_", line[22:26].strip(), line[26].strip()


def residue_name(line: str) -> str:
    return line[17:20].strip().upper()


def atom_altloc(line: str) -> str:
    return line[16].strip()


def parse_atom_polymers(pdb_path: Path) -> OrderedDict[str, list[str]]:
    """Return chain -> residue names from ATOM records in first-seen order."""

    chains: OrderedDict[str, list[str]] = OrderedDict()
    seen_residues: set[tuple[str, str, str]] = set()

    with pdb_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue

            altloc = atom_altloc(line)
            if altloc and altloc not in {"A", "1"}:
                continue

            key = residue_key(line)
            if key in seen_residues:
                continue

            seen_residues.add(key)
            chain_id = key[0]
            chains.setdefault(chain_id, []).append(residue_name(line))

    return chains


def parse_hetatm_ligands(pdb_path: Path) -> list[str]:
    """Return unique non-polymer HETATM residue names in first-seen order."""

    ligands: list[str] = []
    seen: set[tuple[str, str, str, str]] = set()

    with pdb_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("HETATM"):
                continue

            res_name = residue_name(line)
            if res_name in DEFAULT_SKIP_HETATM:
                continue

            key = (*residue_key(line), res_name)
            if key in seen:
                continue

            seen.add(key)
            ligands.append(res_name)

    return ligands


def classify_chain(residue_names: Iterable[str]) -> tuple[str, str]:
    residues = list(residue_names)
    protein_hits = sum(name in PROTEIN_RESIDUES for name in residues)
    dna_hits = sum(name in DNA_RESIDUES for name in residues)
    rna_hits = sum(name in RNA_RESIDUES for name in residues)

    if protein_hits >= dna_hits and protein_hits >= rna_hits and protein_hits > 0:
        sequence = "".join(PROTEIN_RESIDUES.get(name, "X") for name in residues)
        return "protein", sequence

    if dna_hits >= rna_hits and dna_hits > 0:
        sequence = "".join(DNA_RESIDUES.get(name, "N") for name in residues)
        return "dna", sequence

    if rna_hits > 0:
        sequence = "".join(RNA_RESIDUES.get(name, "N") for name in residues)
        return "rna", sequence

    sequence = "X" * len(residues)
    return "protein", sequence


def af3_chain_id(index: int) -> str:
    """Return AF3-compatible IDs using AF3's reverse spreadsheet order."""

    alphabet = string.ascii_uppercase
    width = 1
    remaining = index

    while remaining >= len(alphabet) ** width:
        remaining -= len(alphabet) ** width
        width += 1

    chars = []
    for _ in range(width):
        chars.append(alphabet[remaining % len(alphabet)])
        remaining //= len(alphabet)

    return "".join(chars)


def build_af3_json(
    pdb_path: Path,
    name: str,
    seeds: list[int],
    renumber_chain_ids: bool,
    include_ligands: bool,
) -> dict:
    chains = parse_atom_polymers(pdb_path)
    if not chains:
        raise PdbParseError(f"No ATOM polymer chains found in {pdb_path}")

    used_ids: set[str] = set()
    sequences: list[dict] = []

    for index, (pdb_chain_id, residues) in enumerate(chains.items()):
        entity_type, sequence = classify_chain(residues)
        proposed_id = (
            pdb_chain_id
            if not renumber_chain_ids and pdb_chain_id != "_"
            else af3_chain_id(index)
        )
        proposed_id = proposed_id.upper()
        af3_id = (
            proposed_id
            if proposed_id and proposed_id not in used_ids
            else af3_chain_id(index)
        )
        used_ids.add(af3_id)

        entity = {
            "id": af3_id,
            "sequence": sequence,
        }
        sequences.append({entity_type: entity})

    if include_ligands:
        for ligand_index, ccd_code in enumerate(
            parse_hetatm_ligands(pdb_path), start=len(sequences)
        ):
            ligand_id = af3_chain_id(ligand_index)
            while ligand_id in used_ids:
                ligand_index += 1
                ligand_id = af3_chain_id(ligand_index)
            used_ids.add(ligand_id)
            sequences.append({"ligand": {"id": ligand_id, "ccdCodes": [ccd_code]}})

    return {
        "name": name,
        "modelSeeds": seeds,
        "sequences": sequences,
        "dialect": AF3_DIALECT,
        "version": AF3_VERSION,
    }


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert one PDB file or a directory of PDB files to AlphaFold 3 inference JSON."
    )
    parser.add_argument("input", type=Path, help="Input PDB file or directory")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help=(
            "Output JSON file for a single PDB, or output directory for an input "
            "directory. Defaults to <pdb_stem>_af3.json or <input_dir>/af3_json."
        ),
    )
    parser.add_argument(
        "--name",
        help="Job name written to JSON. Defaults to the input PDB stem.",
    )
    parser.add_argument(
        "--seeds",
        type=parse_seeds,
        default=[1],
        help="Comma-separated model seeds. Default: 1",
    )
    parser.add_argument(
        "--renumber-chain-ids",
        action="store_true",
        help="Use AF3-generated IDs A, B, ..., Z, AA, BA, ... instead of PDB chain IDs.",
    )
    parser.add_argument(
        "--include-ligands",
        action="store_true",
        help="Add non-water HETATM residues as CCD ligand entries.",
    )
    return parser.parse_args()


def write_one_json(args: argparse.Namespace, pdb_path: Path, output_path: Path) -> dict:
    name = args.name or pdb_path.stem
    af3_input = build_af3_json(
        pdb_path=pdb_path,
        name=name,
        seeds=args.seeds,
        renumber_chain_ids=args.renumber_chain_ids,
        include_ligands=args.include_ligands,
    )

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(af3_input, handle, indent=2)
        handle.write("\n")

    return af3_input


def main() -> int:
    args = parse_args()
    input_path = args.input
    if not input_path.exists():
        print(f"error: input does not exist: {input_path}", file=sys.stderr)
        return 2

    if input_path.is_dir():
        if args.name:
            print(
                "error: --name can only be used when converting a single PDB file",
                file=sys.stderr,
            )
            return 2

        output_dir = args.output or input_path / "af3_json"
        output_dir.mkdir(parents=True, exist_ok=True)
        pdb_paths = sorted(input_path.rglob("*.pdb"))
        if not pdb_paths:
            print(
                f"error: no .pdb files found recursively in {input_path}",
                file=sys.stderr,
            )
            return 1

        wrote = 0
        for pdb_path in pdb_paths:
            output_path = output_dir / f"{pdb_path.stem}.json"
            try:
                af3_input = write_one_json(args, pdb_path, output_path)
            except PdbParseError as exc:
                print(f"skip: {exc}", file=sys.stderr)
                continue

            wrote += 1
            print(f"Wrote {output_path} ({len(af3_input['sequences'])} entities)")

        print(f"Done: wrote {wrote} JSON files to {output_dir}")
        return 0 if wrote else 1

    output_path = args.output or input_path.with_name(f"{input_path.stem}_af3.json")
    try:
        af3_input = write_one_json(args, input_path, output_path)
    except PdbParseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {output_path} ({len(af3_input['sequences'])} entities)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
