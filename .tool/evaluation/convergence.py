from __future__ import annotations

import json
import math
from pathlib import Path

from project_tool.md.trajectory_schema import TRUE_TRAJECTORY_ANALYSIS


CONVERGENCE_SCHEMA_VERSION = "convergence-msm-fes-proxy-v1"
CONVERGENCE_GATE_SCHEMA_VERSION = "convergence-gate-v1"


def build_convergence_report(run_dir: Path, iteration: int, settings: dict) -> dict:
    """Build deterministic MSM/FES/convergence proxy artifacts from available metrics.

    Args:
        run_dir: Active run directory.
        iteration: Current iteration to summarize through.
        settings: Run settings.

    Returns:
        Serializable convergence payload.
    """

    rows = [_iteration_row(run_dir, idx) for idx in range(1, iteration + 1)]
    rows = [row for row in rows if row]
    feature_matrix = [_feature_vector(row) for row in rows]
    states = _assign_states(feature_matrix)
    transition_counts = _transition_counts(states)
    novelty = _state_novelty(states)
    fes_proxy = _fes_proxy(states)
    information_gain = _information_gain_summary(rows, states, novelty)
    payload = {
        "schema_version": CONVERGENCE_SCHEMA_VERSION,
        "iteration": iteration,
        "feature_names": [
            "proxy_score",
            "diversity_score",
            "redundancy_rate",
            "invalid_file_count",
            "stable_fraction",
            "mean_confidence",
            "label_count",
            "conformation_state_count",
            "stable_state_count",
            "md_coverage_fraction",
            "md_replicate_coverage_fraction",
            "coverage_incomplete",
        ],
        "rows": rows,
        "feature_matrix": feature_matrix,
        "state_assignment": states,
        "transition_counts": transition_counts,
        "free_energy_surface_proxy": fes_proxy,
        "coverage": {
            "state_count": len(set(states)),
            "visited_states": sorted(set(states)),
            "state_novelty_by_iteration": novelty,
            "latest_conformation_state_count": rows[-1].get("conformation_state_count") if rows else 0,
            "latest_md_coverage_fraction": rows[-1].get("md_coverage_fraction") if rows else 0.0,
            "latest_md_replicate_coverage_fraction": rows[-1].get("md_replicate_coverage_fraction") if rows else 0.0,
        },
        "candidate_state_summary_by_iteration": [
            {
                "iteration": row.get("iteration"),
                "conformation_state_count": row.get("conformation_state_count"),
                "stable_state_count": row.get("stable_state_count"),
                "md_coverage_fraction": row.get("md_coverage_fraction"),
                "md_replicate_coverage_fraction": row.get("md_replicate_coverage_fraction"),
                "coverage_incomplete": row.get("coverage_incomplete"),
            }
            for row in rows
        ],
        "stable_fraction_by_iteration": [row.get("stable_fraction") for row in rows],
        "uncertainty_by_iteration": [_uncertainty(row) for row in rows],
        "information_gain": information_gain,
        "limitations": [
            "This is a proxy report built from compact per-iteration metrics and MD labels, not a full trajectory MSM.",
            "FES values are occupancy-derived proxies and require longer trajectories for thermodynamic claims.",
            "Information-gain classes separate trajectory/MD evidence from proxy-only metric changes; proxy-only changes must not be treated as physical learning closure.",
        ],
    }
    output_dir = run_dir / "artifacts" / "convergence" / f"iter_{iteration:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = output_dir / "feature_matrix.json"
    matrix_path.write_text(json.dumps({"feature_names": payload["feature_names"], "rows": rows, "feature_matrix": feature_matrix}, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["feature_matrix_path"] = str(matrix_path.relative_to(run_dir))
    report_path = output_dir / "convergence_report.md"
    report_path.write_text(render_convergence_report(payload), encoding="utf-8")
    payload["report_path"] = str(report_path.relative_to(run_dir))
    summary_path = output_dir / "convergence_summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["summary_path"] = str(summary_path.relative_to(run_dir))
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def build_convergence_gate(run_dir: Path, iteration: int, settings: dict, convergence: dict | None = None) -> dict:
    """Build an evidence-backed convergence gate decision.

    Args:
        run_dir: Active run directory.
        iteration: Current iteration to evaluate.
        settings: Run settings with optional convergence thresholds.
        convergence: Optional convergence summary already built for this iteration.

    Returns:
        Serializable convergence-gate payload with stop/continue reasons.
    """

    convergence = convergence or _read_json(run_dir / f"artifacts/convergence/iter_{iteration:03d}/convergence_summary.json", {})
    physical = _read_json(run_dir / f"artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.json", {})
    conformation = _read_json(run_dir / f"artifacts/conformation/iter_{iteration:03d}/conformation_evidence.json", {})
    trajectory_dir = run_dir / "artifacts" / "trajectory_analysis" / f"iter_{iteration:03d}"
    fes = _read_json(trajectory_dir / "fes_summary.json", {})
    msm = _read_json(trajectory_dir / "msm_summary.json", {})
    metrics = _read_json(run_dir / f"artifacts/experiments/iter_{iteration:03d}/metrics.json", {})

    thresholds = _gate_thresholds(settings)
    sampling = conformation.get("sampling_sufficiency", {})
    coverage = convergence.get("coverage", {})
    stable_state_count = max(
        int(conformation.get("stable_state_count", 0) or 0),
        int((conformation.get("sampling_sufficiency", {}) or {}).get("stable_state_count", 0) or 0),
        int(coverage.get("stable_state_count", 0) or 0),
        int(_latest_row_value(convergence, "stable_state_count")),
    )
    md_coverage_fraction = max(
        _safe_float(sampling.get("coverage_fraction"), 0.0),
        _safe_float(coverage.get("latest_md_coverage_fraction"), 0.0),
        _safe_float(_latest_row_value(convergence, "md_coverage_fraction"), 0.0),
    )
    replicate_coverage_fraction = max(
        _safe_float(sampling.get("replicate_coverage_fraction"), 0.0),
        _safe_float(coverage.get("latest_md_replicate_coverage_fraction"), 0.0),
        _safe_float(_latest_row_value(convergence, "md_replicate_coverage_fraction"), 0.0),
    )
    stable_fraction = max(
        _safe_float(physical.get("stable_fraction"), 0.0),
        _safe_float(_latest_row_value(convergence, "stable_fraction"), 0.0),
    )
    label_count = int(physical.get("label_count", _latest_row_value(convergence, "label_count")) or 0)
    invalid_count = int(metrics.get("invalid_file_count", _latest_row_value(convergence, "invalid_file_count")) or 0)
    preflight_rejected = int(physical.get("preflight_rejected_count", 0) or 0)
    true_fes = fes.get("label_source") == TRUE_TRAJECTORY_ANALYSIS and fes.get("fes_status") == "fes_derived"
    true_msm = msm.get("label_source") == TRUE_TRAJECTORY_ANALYSIS and msm.get("msm_status") == "msm_derived"
    transition_count = int(msm.get("interstate_transition_count", 0) or 0)
    physical_pass_rate = _physical_pass_rate(physical, label_count, stable_fraction, invalid_count, preflight_rejected)

    criteria = {
        "coverage": {
            "passed": md_coverage_fraction >= thresholds["min_md_coverage_fraction"]
            and replicate_coverage_fraction >= thresholds["min_replicate_coverage_fraction"]
            and not bool(sampling.get("coverage_incomplete")),
            "observed": {
                "md_coverage_fraction": round(md_coverage_fraction, 4),
                "replicate_coverage_fraction": round(replicate_coverage_fraction, 4),
                "coverage_incomplete": bool(sampling.get("coverage_incomplete")),
            },
            "required": {
                "min_md_coverage_fraction": thresholds["min_md_coverage_fraction"],
                "min_replicate_coverage_fraction": thresholds["min_replicate_coverage_fraction"],
                "coverage_incomplete": False,
            },
        },
        "stable_basin": {
            "passed": stable_fraction >= thresholds["min_stable_fraction"]
            and stable_state_count >= thresholds["min_stable_state_count"],
            "observed": {
                "stable_fraction": round(stable_fraction, 4),
                "stable_state_count": stable_state_count,
                "label_count": label_count,
            },
            "required": {
                "min_stable_fraction": thresholds["min_stable_fraction"],
                "min_stable_state_count": thresholds["min_stable_state_count"],
            },
        },
        "fel_msm": {
            "passed": true_fes and true_msm,
            "observed": {
                "fes_status": fes.get("fes_status", "missing"),
                "fes_label_source": fes.get("label_source", "missing"),
                "msm_status": msm.get("msm_status", "missing"),
                "msm_label_source": msm.get("label_source", "missing"),
            },
            "required": {
                "fes_status": "fes_derived",
                "msm_status": "msm_derived",
                "label_source": TRUE_TRAJECTORY_ANALYSIS,
            },
        },
        "transition_path": {
            "passed": true_msm and transition_count >= thresholds["min_interstate_transition_count"],
            "observed": {"interstate_transition_count": transition_count},
            "required": {"min_interstate_transition_count": thresholds["min_interstate_transition_count"]},
        },
        "physical_pass_rate": {
            "passed": physical_pass_rate >= thresholds["min_physical_pass_rate"]
            and invalid_count <= thresholds["max_invalid_file_count"]
            and preflight_rejected <= thresholds["max_preflight_rejected_count"],
            "observed": {
                "physical_pass_rate": round(physical_pass_rate, 4),
                "invalid_file_count": invalid_count,
                "preflight_rejected_count": preflight_rejected,
            },
            "required": {
                "min_physical_pass_rate": thresholds["min_physical_pass_rate"],
                "max_invalid_file_count": thresholds["max_invalid_file_count"],
                "max_preflight_rejected_count": thresholds["max_preflight_rejected_count"],
            },
        },
    }
    failed = [name for name, item in criteria.items() if not item["passed"]]
    minimum_iteration_ok = iteration >= thresholds["min_iteration_before_stop"]
    if not minimum_iteration_ok:
        failed.append("minimum_iteration_before_stop")
    decision = "stop" if not failed else "continue"
    continue_reasons = _continue_reasons(failed, criteria, thresholds, iteration)
    stop_reason = (
        "All convergence-gate criteria passed with trajectory-derived FEL/MSM evidence and physically supported candidates."
        if decision == "stop"
        else ""
    )
    payload = {
        "schema_version": CONVERGENCE_GATE_SCHEMA_VERSION,
        "iteration": iteration,
        "decision": decision,
        "should_stop": decision == "stop",
        "continue_reason": "; ".join(continue_reasons),
        "stop_reason": stop_reason,
        "failed_criteria": failed,
        "criteria": criteria,
        "thresholds": thresholds,
        "evidence_paths": {
            "metrics": f"artifacts/experiments/iter_{iteration:03d}/metrics.json",
            "physical_labels": f"artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.json",
            "conformation": f"artifacts/conformation/iter_{iteration:03d}/conformation_evidence.json",
            "convergence": f"artifacts/convergence/iter_{iteration:03d}/convergence_summary.json",
            "trajectory_fes": f"artifacts/trajectory_analysis/iter_{iteration:03d}/fes_summary.json" if fes else "",
            "trajectory_msm": f"artifacts/trajectory_analysis/iter_{iteration:03d}/msm_summary.json" if msm else "",
        },
        "anti_overclaim": {
            "proxy_fes_or_msm_never_satisfies_stop": True,
            "true_trajectory_required_for_stop": True,
            "stop_requires_all_criteria": True,
        },
    }
    output_dir = run_dir / "artifacts" / "convergence" / f"iter_{iteration:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    gate_path = output_dir / "convergence_gate.json"
    gate_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = output_dir / "convergence_gate.md"
    report_path.write_text(render_convergence_gate_report(payload), encoding="utf-8")
    payload["gate_path"] = str(gate_path.relative_to(run_dir))
    payload["gate_report_path"] = str(report_path.relative_to(run_dir))
    gate_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def render_convergence_report(payload: dict) -> str:
    """Render a convergence proxy report.

    Args:
        payload: Convergence payload.

    Returns:
        Markdown report.
    """

    lines = [
        f"# MSM/FES/Convergence Proxy Report Iteration {payload.get('iteration')}",
        "",
        f"- Rows: {len(payload.get('rows', []))}",
        f"- State count: {payload.get('coverage', {}).get('state_count')}",
        f"- Latest conformation states: {payload.get('coverage', {}).get('latest_conformation_state_count')}",
        f"- Latest MD coverage fraction: {payload.get('coverage', {}).get('latest_md_coverage_fraction')}",
        f"- Latest MD replicate coverage fraction: {payload.get('coverage', {}).get('latest_md_replicate_coverage_fraction')}",
        f"- Visited states: {payload.get('coverage', {}).get('visited_states')}",
        f"- Transition counts: `{payload.get('transition_counts')}`",
        f"- Latest information-gain class: `{payload.get('information_gain', {}).get('latest', {}).get('primary_class', 'n/a')}`",
        "",
        "## Information Gain",
        "",
        f"- Overall class counts: `{payload.get('information_gain', {}).get('class_counts', {})}`",
        f"- Latest gain sources: `{payload.get('information_gain', {}).get('latest', {}).get('gain_sources', [])}`",
        f"- Latest repeated sampling: `{payload.get('information_gain', {}).get('latest', {}).get('repeated_sampling', 'n/a')}`",
        "",
        "## Iteration Rows",
        "",
    ]
    for row, state in zip(payload.get("rows", []), payload.get("state_assignment", [])):
        lines.append(
            f"- iter_{int(row['iteration']):03d}: state={state}, proxy={row.get('proxy_score')}, diversity={row.get('diversity_score')}, stable_fraction={row.get('stable_fraction')}, labels={row.get('label_count')}, conformation_states={row.get('conformation_state_count')}, md_coverage={row.get('md_coverage_fraction')}, replicate_coverage={row.get('md_replicate_coverage_fraction')}"
        )
    lines.extend(["", "## Information-Gain Records", ""])
    for item in payload.get("information_gain", {}).get("records", []):
        lines.append(
            f"- iter_{int(item.get('iteration', 0)):03d}: class=`{item.get('primary_class')}`, sources={item.get('gain_sources')}, repeated=`{item.get('repeated_sampling')}`, deltas=`{item.get('deltas')}`"
        )
    lines.extend(["", "## FES Proxy", ""])
    for item in payload.get("free_energy_surface_proxy", []):
        lines.append(f"- state {item['state']}: occupancy={item['occupancy']}, delta_g_proxy={item['delta_g_proxy']}")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in payload.get("limitations", []))
    lines.append("")
    return "\n".join(lines)


def render_convergence_gate_report(payload: dict) -> str:
    """Render a convergence gate report.

    Args:
        payload: Convergence-gate payload.

    Returns:
        Markdown report.
    """

    lines = [
        f"# Convergence Gate Iteration {payload.get('iteration')}",
        "",
        f"- Decision: `{payload.get('decision')}`",
        f"- Should stop: `{payload.get('should_stop')}`",
        f"- Stop reason: {payload.get('stop_reason') or 'n/a'}",
        f"- Continue reason: {payload.get('continue_reason') or 'n/a'}",
        "",
        "## Criteria",
        "",
    ]
    for name, item in payload.get("criteria", {}).items():
        lines.extend(
            [
                f"### {name}",
                "",
                f"- Passed: `{item.get('passed')}`",
                f"- Observed: `{item.get('observed')}`",
                f"- Required: `{item.get('required')}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Anti-overclaim",
            "",
            "- Stop requires true trajectory-derived FES/MSM evidence; deterministic proxy artifacts can only produce `continue`.",
            "- Stop requires all gate criteria to pass.",
            "",
        ]
    )
    return "\n".join(lines)


def _iteration_row(run_dir: Path, iteration: int) -> dict | None:
    """Read one iteration row from metrics and physical labels.

    Args:
        run_dir: Active run directory.
        iteration: Iteration number.

    Returns:
        Row dictionary or None when no evidence exists.
    """

    metrics = _read_json(run_dir / f"artifacts/experiments/iter_{iteration:03d}/metrics.json", {})
    physical = _read_json(run_dir / f"artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.json", {})
    conformation = _read_json(run_dir / f"artifacts/conformation/iter_{iteration:03d}/conformation_evidence.json", {})
    if not metrics and not physical and not conformation:
        return None
    sampling = conformation.get("sampling_sufficiency", {})
    trajectory_merge = physical.get("trajectory_merge", {}) if isinstance(physical.get("trajectory_merge"), dict) else {}
    label_source_counts = physical.get("label_source_counts", {}) if isinstance(physical.get("label_source_counts"), dict) else {}
    true_trajectory_label_count = int(
        physical.get("true_trajectory_label_count")
        or physical.get("true_trajectory_merged_label_count")
        or trajectory_merge.get("true_trajectory_merged_label_count")
        or label_source_counts.get(TRUE_TRAJECTORY_ANALYSIS)
        or 0
    )
    trajectory_state_label_count = int(
        physical.get("trajectory_state_label_count")
        or trajectory_merge.get("trajectory_state_label_count")
        or 0
    )
    label_count = int(float(physical.get("label_count") or 0))
    stable_fraction = _num(physical.get("stable_fraction"))
    invalid_count = int(float(metrics.get("invalid_file_count") or 0))
    preflight_rejected = int(float(physical.get("preflight_rejected_count") or 0))
    return {
        "iteration": iteration,
        "proxy_score": _num(metrics.get("proxy_score")),
        "diversity_score": _num(metrics.get("diversity_score")),
        "redundancy_rate": _num(metrics.get("redundancy_rate")),
        "invalid_file_count": _num(metrics.get("invalid_file_count")),
        "stable_fraction": stable_fraction,
        "mean_confidence": _num(physical.get("mean_confidence")),
        "label_count": _num(label_count),
        "conformation_state_count": _num(len(conformation.get("states", []))),
        "stable_state_count": _num(sum(1 for item in conformation.get("states", []) if float(item.get("md_stable_fraction", 0.0) or 0.0) > 0.0)),
        "md_coverage_fraction": _num(sampling.get("coverage_fraction")),
        "md_replicate_coverage_fraction": _num(sampling.get("replicate_coverage_fraction", sampling.get("coverage_fraction"))),
        "coverage_incomplete": 1.0 if sampling.get("coverage_incomplete") else 0.0,
        "physical_pass_rate": round(_physical_pass_rate(physical, label_count, stable_fraction, invalid_count, preflight_rejected), 4),
        "true_trajectory_label_count": _num(true_trajectory_label_count),
        "trajectory_state_label_count": _num(trajectory_state_label_count),
    }


def _feature_vector(row: dict) -> list[float]:
    """Convert row into numeric feature vector.

    Args:
        row: Iteration row.

    Returns:
        Numeric feature vector.
    """

    return [
        float(row.get("proxy_score") or 0.0),
        float(row.get("diversity_score") or 0.0),
        float(row.get("redundancy_rate") or 0.0),
        float(row.get("invalid_file_count") or 0.0),
        float(row.get("stable_fraction") or 0.0),
        float(row.get("mean_confidence") or 0.0),
        float(row.get("label_count") or 0.0),
        float(row.get("conformation_state_count") or 0.0),
        float(row.get("stable_state_count") or 0.0),
        float(row.get("md_coverage_fraction") or 0.0),
        float(row.get("md_replicate_coverage_fraction") or 0.0),
        float(row.get("coverage_incomplete") or 0.0),
    ]


def _assign_states(feature_matrix: list[list[float]]) -> list[str]:
    """Assign coarse states from stable fraction and diversity features.

    Args:
        feature_matrix: Feature matrix.

    Returns:
        List of state labels.
    """

    states = []
    for vector in feature_matrix:
        diversity = vector[1]
        stable = vector[4]
        invalid = vector[3]
        coverage_incomplete = vector[11] > 0
        conformation_states = vector[7]
        stable_states = vector[8]
        if coverage_incomplete:
            states.append("coverage_incomplete")
        elif invalid > 0:
            states.append("invalid_risk")
        elif stable_states >= 2:
            states.append("multi_stable_basin")
        elif stable >= 0.65:
            states.append("stable_basin")
        elif diversity >= 0.6 or conformation_states >= 3:
            states.append("diverse_search")
        elif stable > 0:
            states.append("mixed_transition")
        else:
            states.append("unlabeled_search")
    return states


def _transition_counts(states: list[str]) -> dict[str, int]:
    """Count state transitions.

    Args:
        states: State labels ordered by iteration.

    Returns:
        Transition count map.
    """

    counts: dict[str, int] = {}
    for left, right in zip(states, states[1:]):
        key = f"{left}->{right}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _state_novelty(states: list[str]) -> list[dict]:
    """Mark first visits of coarse states.

    Args:
        states: State labels ordered by iteration.

    Returns:
        Novelty records.
    """

    seen = set()
    records = []
    for idx, state in enumerate(states, start=1):
        is_new = state not in seen
        seen.add(state)
        records.append({"iteration_index": idx, "state": state, "is_new_state": is_new})
    return records


def _fes_proxy(states: list[str]) -> list[dict]:
    """Compute occupancy-derived free-energy proxy by state.

    Args:
        states: State labels.

    Returns:
        FES proxy records.
    """

    total = max(1, len(states))
    counts = {state: states.count(state) for state in sorted(set(states))}
    max_occupancy = max(counts.values(), default=1) / total
    records = []
    for state, count in counts.items():
        occupancy = count / total
        delta_g = -math.log(max(occupancy, 1e-6) / max(max_occupancy, 1e-6))
        records.append({"state": state, "occupancy": round(occupancy, 4), "delta_g_proxy": round(delta_g, 4)})
    return records


def _uncertainty(row: dict) -> float:
    """Estimate uncertainty from low labels, instability, and proxy weakness.

    Args:
        row: Iteration row.

    Returns:
        Uncertainty proxy.
    """

    label_penalty = 1.0 / (1.0 + float(row.get("label_count") or 0.0))
    stability_penalty = 1.0 - float(row.get("stable_fraction") or 0.0)
    proxy_penalty = 1.0 - float(row.get("proxy_score") or 0.0)
    coverage_penalty = 1.0 - float(row.get("md_coverage_fraction") or 0.0)
    return round(max(0.0, min(1.0, 0.30 * label_penalty + 0.30 * stability_penalty + 0.20 * proxy_penalty + 0.20 * coverage_penalty)), 4)


def _information_gain_summary(rows: list[dict], states: list[str], novelty: list[dict]) -> dict:
    """Classify whether each iteration added physical information or repeated sampling.

    Args:
        rows: Iteration evidence rows.
        states: Coarse convergence state assignment for each row.
        novelty: Per-row coarse-state novelty records.

    Returns:
        Summary with per-iteration gain classes and aggregate counts.
    """

    records = []
    class_counts: dict[str, int] = {}
    previous: dict | None = None
    for idx, row in enumerate(rows):
        state = states[idx] if idx < len(states) else "unknown"
        novelty_record = novelty[idx] if idx < len(novelty) else {}
        record = _iteration_information_gain(row, previous, state, bool(novelty_record.get("is_new_state")))
        records.append(record)
        class_counts[record["primary_class"]] = class_counts.get(record["primary_class"], 0) + 1
        previous = row
    latest = records[-1] if records else {}
    return {
        "schema_version": "iteration-information-gain-v1",
        "latest": latest,
        "records": records,
        "class_counts": dict(sorted(class_counts.items())),
        "anti_overclaim": {
            "proxy_only_change_is_not_physical_learning": True,
            "repeated_sampling_is_not_information_gain": True,
            "true_trajectory_support_requires_true_trajectory_label_delta": True,
        },
    }


def _iteration_information_gain(row: dict, previous: dict | None, state: str, is_new_state: bool) -> dict:
    """Build one iteration information-gain classification record.

    Args:
        row: Current iteration evidence row.
        previous: Previous evidence row or None for the first row.
        state: Current coarse convergence state.
        is_new_state: Whether the coarse state is first visited.

    Returns:
        Serializable information-gain record.
    """

    deltas = {
        "proxy_score_delta": _delta(row, previous, "proxy_score"),
        "diversity_score_delta": _delta(row, previous, "diversity_score"),
        "label_count_delta": _delta(row, previous, "label_count"),
        "md_coverage_fraction_delta": _delta(row, previous, "md_coverage_fraction"),
        "md_replicate_coverage_fraction_delta": _delta(row, previous, "md_replicate_coverage_fraction"),
        "conformation_state_count_delta": _delta(row, previous, "conformation_state_count"),
        "stable_state_count_delta": _delta(row, previous, "stable_state_count"),
        "physical_pass_rate_delta": _delta(row, previous, "physical_pass_rate"),
        "true_trajectory_label_count_delta": _delta(row, previous, "true_trajectory_label_count"),
        "trajectory_state_label_count_delta": _delta(row, previous, "trajectory_state_label_count"),
    }
    gain_sources: list[str] = []
    if previous is None:
        gain_sources.append("initial_observation")
    if is_new_state or deltas["conformation_state_count_delta"] > 0 or deltas["stable_state_count_delta"] > 0:
        gain_sources.append("new_state_coverage")
    if deltas["true_trajectory_label_count_delta"] > 0:
        gain_sources.append("new_true_trajectory_support")
    elif deltas["trajectory_state_label_count_delta"] > 0:
        gain_sources.append("new_trajectory_proxy_support")
    if deltas["label_count_delta"] > 0 or deltas["md_coverage_fraction_delta"] > 0 or deltas["md_replicate_coverage_fraction_delta"] > 0:
        gain_sources.append("new_md_physical_support")
    if deltas["physical_pass_rate_delta"] > 0.02:
        gain_sources.append("improved_physical_pass_rate")
    if not gain_sources and (deltas["proxy_score_delta"] > 0 or deltas["diversity_score_delta"] > 0):
        gain_sources.append("proxy_only_metric_change")
    primary_class = _primary_information_gain_class(gain_sources)
    repeated_sampling = primary_class == "repeated_sampling_or_no_new_evidence"
    return {
        "iteration": int(row.get("iteration") or 0),
        "state": state,
        "primary_class": primary_class,
        "gain_sources": gain_sources,
        "repeated_sampling": repeated_sampling,
        "deltas": {key: round(value, 4) for key, value in deltas.items()},
        "current_values": {
            "label_count": row.get("label_count", 0.0),
            "true_trajectory_label_count": row.get("true_trajectory_label_count", 0.0),
            "trajectory_state_label_count": row.get("trajectory_state_label_count", 0.0),
            "md_coverage_fraction": row.get("md_coverage_fraction", 0.0),
            "md_replicate_coverage_fraction": row.get("md_replicate_coverage_fraction", 0.0),
            "physical_pass_rate": row.get("physical_pass_rate", 0.0),
        },
        "interpretation": _information_gain_interpretation(primary_class),
    }


def _primary_information_gain_class(gain_sources: list[str]) -> str:
    """Select the strongest information-gain class from detected sources.

    Args:
        gain_sources: Ordered gain-source labels.

    Returns:
        Primary gain class.
    """

    priority = [
        ("initial_observation", "initial_observation"),
        ("new_true_trajectory_support", "trajectory_derived_information_gain"),
        ("new_state_coverage", "state_coverage_gain"),
        ("new_md_physical_support", "md_physical_support_gain"),
        ("improved_physical_pass_rate", "physical_pass_rate_gain"),
        ("proxy_only_metric_change", "proxy_only_metric_change"),
    ]
    for source, class_name in priority:
        if source in gain_sources:
            return class_name
    return "repeated_sampling_or_no_new_evidence"


def _information_gain_interpretation(primary_class: str) -> str:
    """Return an anti-overclaim interpretation for an information-gain class.

    Args:
        primary_class: Primary gain class.

    Returns:
        Human-readable interpretation.
    """

    interpretations = {
        "trajectory_derived_information_gain": "true trajectory-derived labels increased and may support physical learning updates",
        "state_coverage_gain": "the iteration expanded sampled state or cluster coverage",
        "md_physical_support_gain": "new MD-derived physical labels or coverage were added",
        "physical_pass_rate_gain": "physical pass rate improved without stronger trajectory-label evidence",
        "proxy_only_metric_change": "only proxy metrics improved; do not claim physical learning closure",
        "initial_observation": "first available iteration row establishes a baseline",
        "repeated_sampling_or_no_new_evidence": "no measurable new evidence source increased versus the previous row",
    }
    return interpretations.get(primary_class, "unclassified information-gain state")


def _delta(row: dict, previous: dict | None, key: str) -> float:
    """Compute a numeric current-minus-previous delta.

    Args:
        row: Current row.
        previous: Previous row or None.
        key: Numeric field name.

    Returns:
        Numeric delta, using zero for missing previous values.
    """

    current = _safe_float(row.get(key), 0.0)
    if previous is None:
        return current
    return current - _safe_float(previous.get(key), 0.0)


def _gate_thresholds(settings: dict) -> dict[str, float | int]:
    """Return convergence-gate thresholds from settings.

    Args:
        settings: Run settings.

    Returns:
        Threshold dictionary.
    """

    return {
        "min_md_coverage_fraction": _safe_float(settings.get("convergence_min_md_coverage_fraction"), 0.6),
        "min_replicate_coverage_fraction": _safe_float(settings.get("convergence_min_replicate_coverage_fraction"), 0.5),
        "min_stable_fraction": _safe_float(settings.get("convergence_min_stable_fraction"), 0.55),
        "min_stable_state_count": int(settings.get("convergence_min_stable_state_count", 1) or 1),
        "min_interstate_transition_count": int(settings.get("convergence_min_interstate_transition_count", 1) or 1),
        "min_physical_pass_rate": _safe_float(settings.get("convergence_min_physical_pass_rate"), 0.6),
        "max_invalid_file_count": int(settings.get("convergence_max_invalid_file_count", 0) or 0),
        "max_preflight_rejected_count": int(settings.get("convergence_max_preflight_rejected_count", 0) or 0),
        "min_iteration_before_stop": int(settings.get("convergence_min_iteration_before_stop", 1) or 1),
    }


def _latest_row_value(convergence: dict, key: str) -> float:
    """Return a numeric value from the latest convergence row.

    Args:
        convergence: Convergence summary payload.
        key: Row key to read.

    Returns:
        Numeric row value or zero.
    """

    rows = convergence.get("rows", [])
    if not rows:
        return 0.0
    return _safe_float(rows[-1].get(key), 0.0)


def _physical_pass_rate(physical: dict, label_count: int, stable_fraction: float, invalid_count: int, preflight_rejected: int) -> float:
    """Estimate physical pass rate from available physical-label summary.

    Args:
        physical: Physical-label summary payload.
        label_count: Number of physical labels.
        stable_fraction: Stable-label fraction.
        invalid_count: Invalid structure count.
        preflight_rejected: MD preflight rejection count.

    Returns:
        Physical pass-rate estimate in [0, 1].
    """

    if "physical_pass_rate" in physical:
        return _safe_float(physical.get("physical_pass_rate"), 0.0)
    if "pass_rate" in physical:
        return _safe_float(physical.get("pass_rate"), 0.0)
    if label_count <= 0:
        return 0.0
    penalty = 0.0
    if invalid_count > 0:
        penalty += 0.25
    if preflight_rejected > 0:
        penalty += 0.25
    return max(0.0, min(1.0, stable_fraction - penalty))


def _continue_reasons(failed: list[str], criteria: dict, thresholds: dict, iteration: int) -> list[str]:
    """Translate failed convergence criteria into actionable reasons.

    Args:
        failed: Failed criterion names.
        criteria: Criterion payloads.
        thresholds: Gate thresholds.
        iteration: Current iteration number.

    Returns:
        Human-readable continue reasons.
    """

    reasons = []
    for name in failed:
        if name == "minimum_iteration_before_stop":
            reasons.append(
                f"iteration {iteration} is below min_iteration_before_stop={thresholds['min_iteration_before_stop']}"
            )
            continue
        observed = criteria.get(name, {}).get("observed", {})
        required = criteria.get(name, {}).get("required", {})
        reasons.append(f"{name} not satisfied; observed={observed}; required={required}")
    return reasons or ["convergence gate has not produced a stop decision"]


def _safe_float(value, default: float = 0.0) -> float:
    """Convert optional scalar to float with fallback.

    Args:
        value: Optional scalar value.
        default: Fallback value.

    Returns:
        Float value.
    """

    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _num(value) -> float:
    """Convert optional scalar to rounded float.

    Args:
        value: Optional value.

    Returns:
        Numeric value.
    """

    if value is None:
        return 0.0
    return round(float(value), 4)


def _read_json(path: Path, default: dict) -> dict:
    """Read a JSON file with a default fallback.

    Args:
        path: JSON file path.
        default: Fallback value.

    Returns:
        Parsed JSON or default.
    """

    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


# End of file: produces compact convergence, MSM-state, and FES proxy artifacts.
