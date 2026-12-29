from __future__ import annotations

import math
from pathlib import Path

from project_tool.structure.mmcif import parse_mmcif_atoms


def md_preflight_thresholds(settings: dict) -> dict:
    """Return deterministic MD resource thresholds.

    Inputs:
        settings: Run settings with optional `md_*` preflight overrides.
    Outputs:
        Threshold dictionary used by selector, protocol, and runtime guards.
    """

    return {
        "min_atom_count": int(settings.get("md_min_atom_count", 3)),
        "max_structure_dimension_nm": float(settings.get("md_max_structure_dimension_nm", 30.0)),
        "max_structure_aspect_ratio": float(settings.get("md_max_structure_aspect_ratio", 20.0)),
        "max_estimated_box_volume_nm3": float(settings.get("md_max_estimated_box_volume_nm3", 25000.0)),
        "max_estimated_solvent_atoms": int(settings.get("md_max_estimated_solvent_atoms", 2_000_000)),
        "solvent_atoms_per_nm3": float(settings.get("md_solvent_atoms_per_nm3", 100.0)),
    }


def preflight_structure_for_md(
    structure_path: Path,
    settings: dict,
    protocol: dict | None = None,
    candidate_id: str | None = None,
) -> dict:
    """Validate a candidate structure before allocating GROMACS MD budget.

    Inputs:
        structure_path: mmCIF path to inspect.
        settings: Run settings with MD resource thresholds.
        protocol: Optional protocol containing box type and padding.
        candidate_id: Optional candidate identifier for diagnostics.
    Outputs:
        Serializable preflight payload with metrics, thresholds, and reasons.
    """

    thresholds = md_preflight_thresholds(settings)
    protocol = protocol or {}
    reasons: list[str] = []
    metrics: dict = {
        "coordinate_unit": "angstrom_input_converted_to_nm_extents",
        "box_type": str(protocol.get("box_type") or settings.get("md_box_type", "dodecahedron")),
        "box_distance_nm": float(protocol.get("box_distance_nm") or settings.get("md_box_distance_nm", 1.0)),
    }

    if not structure_path.exists():
        reasons.append(f"structure file does not exist: {structure_path}")
        return _payload(candidate_id, structure_path, False, reasons, metrics, thresholds)

    atoms = parse_mmcif_atoms(structure_path)
    metrics["atom_count"] = len(atoms)
    metrics["ca_count"] = sum(1 for atom in atoms if atom.atom_name == "CA")
    if len(atoms) < thresholds["min_atom_count"]:
        reasons.append(f"atom_count {len(atoms)} < min_atom_count {thresholds['min_atom_count']}")
        return _payload(candidate_id, structure_path, False, reasons, metrics, thresholds)

    finite = all(math.isfinite(value) for atom in atoms for value in (atom.x, atom.y, atom.z))
    metrics["finite_coordinates"] = finite
    if not finite:
        reasons.append("coordinates include NaN or Inf")
        return _payload(candidate_id, structure_path, False, reasons, metrics, thresholds)

    geometry = _coordinate_geometry_metrics(atoms)
    metrics.update(geometry)
    estimate = estimate_solvation_box(
        max_dimension_nm=geometry["max_dimension_nm"],
        box_distance_nm=metrics["box_distance_nm"],
        box_type=metrics["box_type"],
        solvent_atoms_per_nm3=thresholds["solvent_atoms_per_nm3"],
    )
    metrics.update(estimate)
    reasons.extend(_resource_rejection_reasons(metrics, thresholds))
    return _payload(candidate_id, structure_path, not reasons, reasons, metrics, thresholds)


def estimate_solvation_box(
    max_dimension_nm: float,
    box_distance_nm: float,
    box_type: str,
    solvent_atoms_per_nm3: float,
) -> dict:
    """Estimate the box and solvent scale implied by `gmx editconf`.

    Inputs:
        max_dimension_nm: Largest structure extent in nm.
        box_distance_nm: Requested distance between structure and box wall.
        box_type: GROMACS box type.
        solvent_atoms_per_nm3: Approximate solvent atom density.
    Outputs:
        Estimated edge, volume, and solvent atom count.
    """

    edge_nm = max(0.0, max_dimension_nm) + 2.0 * max(0.0, box_distance_nm)
    volume_nm3 = edge_nm**3 * _box_shape_volume_factor(box_type)
    return {
        "estimated_box_edge_nm": round(edge_nm, 4),
        "estimated_box_volume_nm3": round(volume_nm3, 4),
        "estimated_solvent_atoms": int(round(volume_nm3 * max(0.0, solvent_atoms_per_nm3))),
    }


def validate_gro_box_for_solvation(
    boxed_gro_path: Path,
    settings: dict,
    protocol: dict | None = None,
    candidate_id: str | None = None,
) -> dict:
    """Validate the actual post-`editconf` box before `gmx solvate`.

    Inputs:
        boxed_gro_path: GROMACS `.gro` file produced by `editconf`.
        settings: Run settings with MD resource thresholds.
        protocol: Optional protocol used for the job.
        candidate_id: Optional candidate identifier for diagnostics.
    Outputs:
        Serializable runtime preflight payload.
    """

    thresholds = md_preflight_thresholds(settings)
    protocol = protocol or {}
    reasons: list[str] = []
    metrics = {
        "box_type": str(protocol.get("box_type") or settings.get("md_box_type", "dodecahedron")),
        "box_distance_nm": float(protocol.get("box_distance_nm") or settings.get("md_box_distance_nm", 1.0)),
    }
    if not boxed_gro_path.exists():
        reasons.append(f"boxed structure does not exist: {boxed_gro_path}")
        return _payload(candidate_id, boxed_gro_path, False, reasons, metrics, thresholds)

    try:
        box = read_gro_box_metrics(boxed_gro_path)
    except ValueError as exc:
        reasons.append(str(exc))
        return _payload(candidate_id, boxed_gro_path, False, reasons, metrics, thresholds)

    metrics.update(box)
    metrics["estimated_solvent_atoms"] = int(round(box["box_volume_nm3"] * thresholds["solvent_atoms_per_nm3"]))
    reasons.extend(_runtime_rejection_reasons(metrics, thresholds))
    return _payload(candidate_id, boxed_gro_path, not reasons, reasons, metrics, thresholds)


def read_gro_box_metrics(path: Path) -> dict:
    """Read vector lengths and volume from a GROMACS `.gro` box line.

    Inputs:
        path: `.gro` coordinate file.
    Outputs:
        Dictionary with box vector lengths and box volume in nm^3.
    """

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"empty .gro file: {path}")
    values = [float(part) for part in lines[-1].split()]
    if len(values) == 3:
        a = (values[0], 0.0, 0.0)
        b = (0.0, values[1], 0.0)
        c = (0.0, 0.0, values[2])
    elif len(values) == 9:
        a = (values[0], values[3], values[4])
        b = (values[5], values[1], values[6])
        c = (values[7], values[8], values[2])
    else:
        raise ValueError(f"unsupported .gro box vector count {len(values)} in {path}")
    volume = abs(_determinant_3x3(a, b, c))
    lengths = [_norm(a), _norm(b), _norm(c)]
    return {
        "box_vector_count": len(values),
        "box_vector_lengths_nm": [round(value, 4) for value in lengths],
        "max_box_vector_nm": round(max(lengths), 4),
        "box_volume_nm3": round(volume, 4),
    }


def summarize_rejection(preflight: dict) -> str:
    """Create a compact rejection summary for reports and error messages.

    Inputs:
        preflight: Payload returned by a preflight function.
    Outputs:
        Human-readable one-line summary.
    """

    reasons = preflight.get("reasons") or ["unknown preflight rejection"]
    metrics = preflight.get("metrics", {})
    key_metrics = []
    for name in ["max_dimension_nm", "aspect_ratio", "estimated_box_volume_nm3", "estimated_solvent_atoms", "box_volume_nm3"]:
        if name in metrics:
            key_metrics.append(f"{name}={metrics[name]}")
    suffix = f" ({', '.join(key_metrics)})" if key_metrics else ""
    return "; ".join(str(reason) for reason in reasons) + suffix


def _coordinate_geometry_metrics(atoms: list) -> dict:
    """Compute coordinate extents and aspect ratio for parsed atom records.

    Inputs:
        atoms: Parsed mmCIF atom records with Angstrom coordinates.
    Outputs:
        Geometry metrics in nm and unitless aspect ratio.
    """

    xs = [atom.x for atom in atoms]
    ys = [atom.y for atom in atoms]
    zs = [atom.z for atom in atoms]
    extents_nm = {
        "x": (max(xs) - min(xs)) / 10.0,
        "y": (max(ys) - min(ys)) / 10.0,
        "z": (max(zs) - min(zs)) / 10.0,
    }
    nonzero = [value for value in extents_nm.values() if value > 1e-6]
    min_nonzero = min(nonzero) if nonzero else 0.0
    max_dimension = max(extents_nm.values()) if extents_nm else 0.0
    aspect_ratio = max_dimension / min_nonzero if min_nonzero > 0 else float("inf")
    return {
        "extent_nm": {axis: round(value, 4) for axis, value in extents_nm.items()},
        "max_dimension_nm": round(max_dimension, 4),
        "min_nonzero_dimension_nm": round(min_nonzero, 4),
        "aspect_ratio": round(aspect_ratio, 4) if math.isfinite(aspect_ratio) else "inf",
    }


def _resource_rejection_reasons(metrics: dict, thresholds: dict) -> list[str]:
    """Build structure-level resource rejection reasons.

    Inputs:
        metrics: Structure preflight metrics.
        thresholds: Active MD resource thresholds.
    Outputs:
        List of rejection reason strings.
    """

    reasons: list[str] = []
    max_dimension = float(metrics.get("max_dimension_nm", 0.0))
    aspect = _float_or_inf(metrics.get("aspect_ratio", 0.0))
    box_volume = float(metrics.get("estimated_box_volume_nm3", 0.0))
    solvent_atoms = int(metrics.get("estimated_solvent_atoms", 0))
    if max_dimension > thresholds["max_structure_dimension_nm"]:
        reasons.append(
            f"max_dimension_nm {max_dimension:.4g} > limit {thresholds['max_structure_dimension_nm']:.4g}"
        )
    if aspect > thresholds["max_structure_aspect_ratio"]:
        reasons.append(f"aspect_ratio {aspect:.4g} > limit {thresholds['max_structure_aspect_ratio']:.4g}")
    if box_volume > thresholds["max_estimated_box_volume_nm3"]:
        reasons.append(
            f"estimated_box_volume_nm3 {box_volume:.4g} > limit {thresholds['max_estimated_box_volume_nm3']:.4g}"
        )
    if solvent_atoms > thresholds["max_estimated_solvent_atoms"]:
        reasons.append(
            f"estimated_solvent_atoms {solvent_atoms} > limit {thresholds['max_estimated_solvent_atoms']}"
        )
    return reasons


def _runtime_rejection_reasons(metrics: dict, thresholds: dict) -> list[str]:
    """Build post-`editconf` resource rejection reasons.

    Inputs:
        metrics: Runtime box metrics from a `.gro` file.
        thresholds: Active MD resource thresholds.
    Outputs:
        List of rejection reason strings.
    """

    reasons: list[str] = []
    volume = float(metrics.get("box_volume_nm3", 0.0))
    solvent_atoms = int(metrics.get("estimated_solvent_atoms", 0))
    if volume > thresholds["max_estimated_box_volume_nm3"]:
        reasons.append(f"box_volume_nm3 {volume:.4g} > limit {thresholds['max_estimated_box_volume_nm3']:.4g}")
    if solvent_atoms > thresholds["max_estimated_solvent_atoms"]:
        reasons.append(f"estimated_solvent_atoms {solvent_atoms} > limit {thresholds['max_estimated_solvent_atoms']}")
    return reasons


def _payload(candidate_id: str | None, path: Path, valid: bool, reasons: list[str], metrics: dict, thresholds: dict) -> dict:
    """Build a serializable preflight payload.

    Inputs:
        candidate_id: Optional candidate identifier.
        path: Inspected path.
        valid: Whether the resource preflight passed.
        reasons: Rejection reasons.
        metrics: Preflight metrics.
        thresholds: Thresholds used for the decision.
    Outputs:
        Serializable payload.
    """

    return {
        "schema_version": "md-resource-preflight-v1",
        "candidate_id": candidate_id,
        "path": str(path),
        "valid_for_md": valid,
        "reasons": reasons,
        "metrics": metrics,
        "thresholds": thresholds,
    }


def _box_shape_volume_factor(box_type: str) -> float:
    """Return the approximate volume factor for a GROMACS box type.

    Inputs:
        box_type: GROMACS box type name.
    Outputs:
        Unitless volume factor relative to a cubic box.
    """

    normalized = box_type.lower().strip()
    if normalized == "dodecahedron":
        return math.sqrt(0.5)
    if normalized == "octahedron":
        return 0.77
    return 1.0


def _determinant_3x3(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    """Compute the determinant of three box vectors.

    Inputs:
        a: First box vector.
        b: Second box vector.
        c: Third box vector.
    Outputs:
        Signed volume determinant.
    """

    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _norm(vector: tuple[float, float, float]) -> float:
    """Compute a vector norm.

    Inputs:
        vector: 3D vector.
    Outputs:
        Euclidean norm.
    """

    return math.sqrt(vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2)


def _float_or_inf(value) -> float:
    """Convert a preflight value into a comparable float.

    Inputs:
        value: Numeric value or the string `inf`.
    Outputs:
        Float value.
    """

    if value == "inf":
        return float("inf")
    return float(value)


# End of file: deterministic MD resource preflight and GROMACS box guards.
