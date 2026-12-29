from __future__ import annotations

import math
from pathlib import Path

from project_agents.schemas.structures import AtomRecord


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

SIDECHAIN_HEAVY_ATOMS = {
    "R": ["CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "N": ["CB", "CG", "OD1", "ND2"],
    "D": ["CB", "CG", "OD1", "OD2"],
    "C": ["CB", "SG"],
    "Q": ["CB", "CG", "CD", "OE1", "NE2"],
    "E": ["CB", "CG", "CD", "OE1", "OE2"],
    "H": ["CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "I": ["CB", "CG1", "CG2", "CD1"],
    "L": ["CB", "CG", "CD1", "CD2"],
    "K": ["CB", "CG", "CD", "CE", "NZ"],
    "M": ["CB", "CG", "SD", "CE"],
    "F": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "P": ["CB", "CG", "CD"],
    "S": ["CB", "OG"],
    "T": ["CB", "OG1", "CG2"],
    "W": ["CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "Y": ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "V": ["CB", "CG1", "CG2"],
    "A": ["CB"],
}


def generate_baseline_mmcif(problem_id: str, sequence: str, conformer_id: int) -> str:
    atoms: list[str] = []
    phase = conformer_id * 0.37
    atom_id = 1
    for idx, aa in enumerate(sequence, start=1):
        residue = AA3.get(aa.upper(), "UNK")
        angle = idx * 1.745 + phase
        radius = 2.3 + 0.08 * conformer_id
        ca = (
            radius * math.cos(angle),
            radius * math.sin(angle),
            idx * 1.50 + math.sin(idx * 0.17 + phase) * 0.25,
        )
        backbone = _backbone_atoms(ca, angle)
        sidechain = _sidechain_atoms(aa.upper(), ca, angle)
        for atom_name, coord in [*backbone, *sidechain]:
            atoms.append(_atom_line(atom_id, atom_name, residue, "A", idx, coord[0], coord[1], coord[2]))
            atom_id += 1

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


def _backbone_atoms(ca: tuple[float, float, float], angle: float) -> list[tuple[str, tuple[float, float, float]]]:
    """Build simple heavy backbone coordinates around a CA coordinate.

    Inputs:
        ca: CA coordinate tuple.
        angle: Local helical phase angle.

    Outputs:
        Ordered N, CA, C, O heavy-atom coordinate records.
    """
    tangent = (-math.sin(angle), math.cos(angle), 0.20)
    radial = (math.cos(angle), math.sin(angle), 0.0)
    n = _offset(ca, tangent, -1.20, radial, -0.20)
    c = _offset(ca, tangent, 1.25, radial, 0.20)
    o = _offset(c, radial, 0.35, tangent, 0.45)
    return [("N", n), ("CA", ca), ("C", c), ("O", o)]


def _sidechain_atoms(aa: str, ca: tuple[float, float, float], angle: float) -> list[tuple[str, tuple[float, float, float]]]:
    """Build approximate side-chain heavy atoms for baseline MD compatibility.

    Inputs:
        aa: One-letter residue code.
        ca: CA coordinate tuple.
        angle: Local helical phase angle.

    Outputs:
        Side-chain atom names and approximate coordinates.
    """
    names = SIDECHAIN_HEAVY_ATOMS.get(aa, [])
    if not names:
        return []
    radial = (math.cos(angle), math.sin(angle), 0.10)
    tangent = (-math.sin(angle), math.cos(angle), 0.05)
    coords: list[tuple[str, tuple[float, float, float]]] = []
    for offset_id, name in enumerate(names, start=1):
        radial_scale = 1.45 + 0.65 * offset_id
        tangent_scale = ((offset_id % 3) - 1) * 0.45
        z_scale = ((offset_id % 2) - 0.5) * 0.35
        coord = _offset(ca, radial, radial_scale, tangent, tangent_scale)
        coord = (coord[0], coord[1], coord[2] + z_scale)
        coords.append((name, coord))
    return coords


def _offset(
    base: tuple[float, float, float],
    vector_a: tuple[float, float, float],
    scale_a: float,
    vector_b: tuple[float, float, float],
    scale_b: float,
) -> tuple[float, float, float]:
    return (
        base[0] + vector_a[0] * scale_a + vector_b[0] * scale_b,
        base[1] + vector_a[1] * scale_a + vector_b[1] * scale_b,
        base[2] + vector_a[2] * scale_a + vector_b[2] * scale_b,
    )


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


def mmcif_to_pdb_text(path: Path) -> str:
    """Convert parsed mmCIF atom records into simple PDB ATOM records.

    Inputs:
        path: Source mmCIF file.

    Outputs:
        PDB text suitable as a GROMACS `pdb2gmx` input when the source
        contains a complete enough protein model.
    """
    atoms = parse_mmcif_atoms(path)
    lines: list[str] = []
    for atom_id, atom in enumerate(atoms, start=1):
        element = (atom.atom_name.strip() or "C")[0].upper()
        lines.append(
            f"ATOM  {atom_id:5d} {atom.atom_name:<4s} {atom.residue_name:>3s} {atom.chain_id:1s}"
            f"{atom.residue_index:4d}    {atom.x:8.3f}{atom.y:8.3f}{atom.z:8.3f}"
            f"  1.00 20.00           {element:>2s}"
        )
    lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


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


# End of file: mmCIF generation, parsing, perturbation, and PDB conversion helpers.
