from __future__ import annotations

import math
from pathlib import Path

from src.schemas.structures import AtomRecord


AA3 = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}


def generate_baseline_mmcif(problem_id: str, sequence: str, conformer_id: int) -> str:
    atoms: list[str] = []
    phase = conformer_id * 0.37
    for idx, aa in enumerate(sequence, start=1):
        residue = AA3.get(aa.upper(), "UNK")
        angle = idx * 1.745 + phase
        radius = 2.3 + 0.08 * conformer_id
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        z = idx * 1.50 + math.sin(idx * 0.17 + phase) * 0.25
        atoms.append(_atom_line(idx, "CA", residue, "A", idx, x, y, z))

    return "\n".join(
        [
            f"data_{problem_id}_conf{conformer_id}",
            "#",
            "_entry.id " + f"{problem_id}_conf{conformer_id}",
            "#",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_PDB_model_num",
            *atoms,
            "#",
        ]
    ) + "\n"


def parse_mmcif_atoms(path: Path) -> list[AtomRecord]:
    return parse_mmcif_atoms_text(path.read_text(encoding="utf-8"))


def parse_mmcif_atoms_text(text: str) -> list[AtomRecord]:
    atoms: list[AtomRecord] = []
    columns: list[str] = []
    in_atom_loop = False
    for raw in text.splitlines():
        line = raw.strip()
        if line == "loop_":
            columns = []
            in_atom_loop = False
            continue
        if line.startswith("_atom_site."):
            columns.append(line.split()[0])
            in_atom_loop = True
            continue
        if line.startswith("#"):
            columns = []
            in_atom_loop = False
            continue
        if not line.startswith(("ATOM ", "HETATM ")):
            continue
        parts = line.split()
        atom = _parse_atom_parts(parts, columns if in_atom_loop else [])
        if atom:
            atoms.append(atom)
    return atoms


def perturb_mmcif_coordinates(text: str, conformer_id: int, strength: float = 1.0) -> str:
    lines: list[str] = []
    columns: list[str] = []
    in_atom_loop = False
    for raw in text.splitlines():
        line = raw.strip()
        if line == "loop_":
            columns = []
            in_atom_loop = False
            lines.append(raw)
            continue
        if line.startswith("_atom_site."):
            columns.append(line.split()[0])
            in_atom_loop = True
            lines.append(raw)
            continue
        if line.startswith("#"):
            columns = []
            in_atom_loop = False
            lines.append(raw)
            continue
        if in_atom_loop and line.startswith(("ATOM ", "HETATM ")):
            lines.append(_perturb_atom_line(line, columns, conformer_id, strength))
            continue
        lines.append(raw)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _atom_line(
    atom_id: int,
    atom_name: str,
    residue: str,
    chain_id: str,
    residue_index: int,
    x: float,
    y: float,
    z: float,
) -> str:
    element = atom_name[0]
    return (
        f"ATOM {atom_id} {element} {atom_name} {residue} {chain_id} {residue_index} "
        f"{x:.3f} {y:.3f} {z:.3f} 1.00 20.00 1"
    )


def _parse_atom_parts(parts: list[str], columns: list[str]) -> AtomRecord | None:
    if columns:
        try:
            atom_name = parts[_idx(columns, "_atom_site.label_atom_id")]
            residue_name = parts[_idx(columns, "_atom_site.label_comp_id")]
            chain_id = parts[_idx_any(columns, ["_atom_site.label_asym_id", "_atom_site.auth_asym_id"])]
            residue_index = int(float(parts[_idx_any(columns, ["_atom_site.label_seq_id", "_atom_site.auth_seq_id"])]))
            x = float(parts[_idx(columns, "_atom_site.Cartn_x")])
            y = float(parts[_idx(columns, "_atom_site.Cartn_y")])
            z = float(parts[_idx(columns, "_atom_site.Cartn_z")])
            return AtomRecord(atom_name, residue_name, chain_id, residue_index, x, y, z)
        except (ValueError, IndexError):
            return None
    if len(parts) < 13:
        return None
    try:
        return AtomRecord(
            atom_name=parts[3],
            residue_name=parts[4],
            chain_id=parts[5],
            residue_index=int(parts[6]),
            x=float(parts[7]),
            y=float(parts[8]),
            z=float(parts[9]),
        )
    except ValueError:
        return None


def _perturb_atom_line(line: str, columns: list[str], conformer_id: int, strength: float) -> str:
    parts = line.split()
    try:
        x_i = _idx(columns, "_atom_site.Cartn_x")
        y_i = _idx(columns, "_atom_site.Cartn_y")
        z_i = _idx(columns, "_atom_site.Cartn_z")
        residue_i = _idx_any(columns, ["_atom_site.label_seq_id", "_atom_site.auth_seq_id"])
        residue_index = int(float(parts[residue_i]))
        phase = conformer_id * 0.53
        amplitude = 0.35 * strength * max(0, conformer_id - 1)
        dx = amplitude * math.sin(residue_index * 0.173 + phase)
        dy = amplitude * math.cos(residue_index * 0.131 + phase)
        dz = amplitude * math.sin(residue_index * 0.097 + phase) * 0.5
        parts[x_i] = f"{float(parts[x_i]) + dx:.3f}"
        parts[y_i] = f"{float(parts[y_i]) + dy:.3f}"
        parts[z_i] = f"{float(parts[z_i]) + dz:.3f}"
    except (ValueError, IndexError):
        return line
    return " ".join(parts)


def _idx(columns: list[str], name: str) -> int:
    return columns.index(name)


def _idx_any(columns: list[str], names: list[str]) -> int:
    for name in names:
        if name in columns:
            return columns.index(name)
    raise ValueError(f"missing any mmCIF column: {names}")
