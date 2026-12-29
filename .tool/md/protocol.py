from __future__ import annotations

import json
from pathlib import Path

from project_tool.md.preflight import preflight_structure_for_md
from project_tool.md.preflight import summarize_rejection


def build_protocol_bundle(run_dir: Path, iteration: int, query_batch: dict, settings: dict | None = None) -> dict:
    """Write GROMACS protocol files and manifests for selected MD queries.

    Inputs:
        run_dir: Run directory that owns artifacts.
        iteration: Current active-learning iteration.
        query_batch: Selection payload produced by ActiveLearningStrategyAgent.
        settings: Run settings with MD preflight thresholds.

    Outputs:
        A serializable protocol bundle manifest listing job directories.
    """
    settings = settings or {}
    jobs: list[dict] = []
    rejected_jobs: list[dict] = [_normalize_selection_rejection(item) for item in query_batch.get("rejected_candidates", [])]
    for query in query_batch.get("queries", []):
        candidate_id = query["candidate_id"]
        protocol = query["protocol"]
        preflight = preflight_structure_for_md(
            run_dir / query["structure_path"],
            settings,
            protocol=protocol,
            candidate_id=candidate_id,
        )
        if not preflight["valid_for_md"]:
            rejected_jobs.append(
                {
                    "candidate_id": candidate_id,
                    "problem_id": query["problem_id"],
                    "conformer_id": query["conformer_id"],
                    "structure_path": query["structure_path"],
                    "stage": "md_protocol_preflight",
                    "reason": summarize_rejection(preflight),
                    "preflight": preflight,
                }
            )
            continue
        for replicate in _replicates_for_query(query):
            stage_jobs = _stage_jobs_for_query(query, protocol)
            for stage in stage_jobs:
                replicate_protocol = dict(protocol)
                replicate_protocol["replicate_id"] = replicate["replicate_id"]
                replicate_protocol["replicate_seed"] = replicate["replicate_seed"]
                replicate_protocol["md_stage_id"] = stage["stage_id"]
                replicate_protocol["md_stage_role"] = stage["stage_role"]
                replicate_protocol["production_ps"] = stage["production_ps"]
                replicate_protocol["stage_run_policy"] = stage["run_policy"]
                replicate_protocol["stage_promotion_rule"] = stage["promotion_rule"]
                stage_suffix = "" if stage["stage_id"] == "single_production" else f"_{stage['stage_id']}"
                md_job_id = f"{candidate_id}_rep{int(replicate['replicate_id']):02d}{stage_suffix}"
                upstream_job_id = None
                if stage["stage_id"] == "long_followup":
                    upstream_job_id = f"{candidate_id}_rep{int(replicate['replicate_id']):02d}_short_screen"
                job_rel = Path("artifacts") / "md" / f"iter_{iteration:03d}" / f"job_{md_job_id}"
                job_dir = run_dir / job_rel
                inputs_dir = job_dir / "inputs"
                inputs_dir.mkdir(parents=True, exist_ok=True)
                mdp_files = _write_mdp_files(inputs_dir, replicate_protocol)
                manifest = {
                    "schema_version": "md-job-manifest-v2",
                    "iteration": iteration,
                    "candidate_id": candidate_id,
                    "md_job_id": md_job_id,
                    "replicate_id": replicate["replicate_id"],
                    "replicate_seed": replicate["replicate_seed"],
                    "md_stage_id": stage["stage_id"],
                    "md_stage_role": stage["stage_role"],
                    "stage_run_policy": stage["run_policy"],
                    "stage_promotion_rule": stage["promotion_rule"],
                    "upstream_md_job_id": upstream_job_id,
                    "md_stage_plan": query.get("md_stage_plan", {}),
                    "problem_id": query["problem_id"],
                    "conformer_id": query["conformer_id"],
                    "structure_path": query["structure_path"],
                    "job_dir": str(job_rel),
                    "inputs_dir": str(job_rel / "inputs"),
                    "gromacs_dir": str(job_rel / "gromacs"),
                    "analysis_dir": str(job_rel / "analysis"),
                    "protocol": replicate_protocol,
                    "mdp_files": mdp_files,
                    "selection_score": query["selection_score"],
                    "selection_reason": query["reason"],
                    "md_preflight": preflight,
                }
                manifest_path = inputs_dir / "md_job_manifest.json"
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
                jobs.append(manifest)
    bundle = {
        "schema_version": "md-protocol-bundle-v1",
        "iteration": iteration,
        "job_count": len(jobs),
        "candidate_count": len({job["candidate_id"] for job in jobs}),
        "replicate_job_count": len({(job["candidate_id"], job["replicate_id"]) for job in jobs}),
        "stage_job_count": len(jobs),
        "short_screen_job_count": sum(1 for job in jobs if job.get("md_stage_id") == "short_screen"),
        "long_followup_job_count": sum(1 for job in jobs if job.get("md_stage_id") == "long_followup"),
        "coverage_report": query_batch.get("coverage_report", {}),
        "rejected_job_count": len(rejected_jobs),
        "rejected_jobs": rejected_jobs,
        "jobs": jobs,
    }
    bundle_path = run_dir / "artifacts" / "md" / f"iter_{iteration:03d}" / "md_protocol_bundle.json"
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle


def _replicates_for_query(query: dict) -> list[dict]:
    """Return replicate definitions for one MD query.

    Inputs:
        query: MD query from ActiveLearningStrategyAgent.
    Outputs:
        List of replicate dictionaries with IDs and seeds.
    """

    replicates = query.get("replicates") or []
    if replicates:
        return replicates
    replicate_count = max(1, int(query.get("replicate_count", 1)))
    return [{"replicate_id": idx, "replicate_seed": 100000 + idx} for idx in range(1, replicate_count + 1)]


def _stage_jobs_for_query(query: dict, protocol: dict) -> list[dict]:
    """Return short-screen and optional long-follow-up stage jobs for a query.

    Inputs:
        query: MD query from ActiveLearningStrategyAgent.
        protocol: Base MD protocol dictionary.

    Outputs:
        Stage dictionaries with production length and execution policy.
    """

    plan = query.get("md_stage_plan", {}) if isinstance(query.get("md_stage_plan"), dict) else {}
    stages = plan.get("stages", []) if isinstance(plan.get("stages"), list) else []
    if not stages:
        return [
            {
                "stage_id": "single_production",
                "stage_role": "production",
                "production_ps": float(protocol.get("production_ps", 0.0)),
                "run_policy": "always",
                "promotion_rule": "not_applicable",
            }
        ]
    normalized: list[dict] = []
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        normalized.append(
            {
                "stage_id": str(stage.get("stage_id") or "short_screen"),
                "stage_role": str(stage.get("stage_role") or "screening"),
                "production_ps": max(float(protocol.get("dt_ps", 0.002)), float(stage.get("production_ps", protocol.get("production_ps", 0.0)))),
                "run_policy": str(stage.get("run_policy") or "always"),
                "promotion_rule": str(stage.get("promotion_rule") or "not_recorded"),
            }
        )
    return normalized or _stage_jobs_for_query({}, protocol)


def _normalize_selection_rejection(item: dict) -> dict:
    """Normalize selector rejections into protocol-bundle rejection records.

    Inputs:
        item: Rejection payload produced by active-learning selection.
    Outputs:
        Rejection payload compatible with downstream MD analysis.
    """

    return {
        "candidate_id": item.get("candidate_id"),
        "problem_id": item.get("problem_id"),
        "conformer_id": item.get("conformer_id"),
        "structure_path": item.get("structure_path"),
        "stage": item.get("stage", "active_learning_preflight"),
        "reason": item.get("reason", "MD selection rejected the candidate before protocol generation"),
        "preflight": item.get("preflight", {}),
        "validation": item.get("validation", {}),
    }


def _write_mdp_files(inputs_dir: Path, protocol: dict) -> dict:
    """Write concrete MDP files for one MD replicate.

    Inputs:
        inputs_dir: Directory for MDP files.
        protocol: MD protocol dictionary with durations and output controls.
    Outputs:
        Mapping from phase name to MDP filename.
    """

    em_path = inputs_dir / "em.mdp"
    nvt_path = inputs_dir / "nvt.mdp"
    npt_path = inputs_dir / "npt.mdp"
    md_path = inputs_dir / "md.mdp"
    dt = float(protocol["dt_ps"])
    cutoff = float(protocol.get("cutoff_nm", 1.2))
    em_steps = int(protocol["em_steps"])
    nvt_steps = max(1, int(float(protocol["nvt_ps"]) / dt))
    npt_steps = max(1, int(float(protocol["npt_ps"]) / dt))
    md_steps = max(1, int(float(protocol["production_ps"]) / dt))
    temperature = float(protocol["temperature_k"])
    pressure = float(protocol["pressure_bar"])
    constraints = protocol.get("constraints", "h-bonds")
    output_interval_steps = max(1, int(protocol.get("output_interval_steps", 5000)))
    em_path.write_text(_em_mdp(em_steps, cutoff), encoding="utf-8")
    seed = int(protocol.get("replicate_seed", -1))
    nvt_path.write_text(_equil_mdp("NVT", nvt_steps, dt, temperature, pressure, constraints, cutoff, output_interval_steps, seed), encoding="utf-8")
    npt_path.write_text(_equil_mdp("NPT", npt_steps, dt, temperature, pressure, constraints, cutoff, output_interval_steps), encoding="utf-8")
    md_path.write_text(_production_mdp(md_steps, dt, temperature, pressure, constraints, cutoff, output_interval_steps, protocol.get("production_ensemble", "NPT")), encoding="utf-8")
    return {
        "em": str(em_path.name),
        "nvt": str(nvt_path.name),
        "npt": str(npt_path.name),
        "md": str(md_path.name),
    }


def _em_mdp(nsteps: int, cutoff: float) -> str:
    """Return a GROMACS energy-minimization MDP string.

    Inputs:
        nsteps: Maximum minimization steps.
        cutoff: Nonbonded cutoff in nm.
    Outputs:
        MDP text.
    """

    return f"""integrator              = steep
emtol                   = 1000.0
emstep                  = 0.01
nsteps                  = {nsteps}
nstlist                 = 10
cutoff-scheme           = Verlet
coulombtype             = PME
rcoulomb                = {cutoff:.3f}
rvdw                    = {cutoff:.3f}
pbc                     = xyz
"""


def _equil_mdp(ensemble: str, nsteps: int, dt: float, temperature: float, pressure: float, constraints: str, cutoff: float, output_interval_steps: int, seed: int = -1) -> str:
    """Return a GROMACS equilibration MDP string.

    Inputs:
        ensemble: Equilibration ensemble label.
        nsteps: Number of integration steps.
        dt: Integration timestep in ps.
        temperature: Target temperature in K.
        pressure: Target pressure in bar.
        constraints: Constraint mode.
        cutoff: Nonbonded cutoff in nm.
        output_interval_steps: Step interval for compressed coordinates, energy, and log output.
        seed: Velocity seed for NVT.
    Outputs:
        MDP text.
    """

    pcoupl = "no" if ensemble == "NVT" else "Berendsen"
    pcoupl_block = "" if ensemble == "NVT" else f"""
pcoupl                  = {pcoupl}
pcoupltype              = isotropic
tau_p                   = 2.0
ref_p                   = {pressure:.3f}
compressibility         = 4.5e-5
refcoord_scaling        = com
"""
    gen_vel = "yes" if ensemble == "NVT" else "no"
    continuation = "no" if ensemble == "NVT" else "yes"
    return f"""define                  = -DPOSRES
integrator              = md
dt                      = {dt:.4f}
nsteps                  = {nsteps}
nstxout-compressed      = {output_interval_steps}
nstenergy               = {output_interval_steps}
nstlog                  = {output_interval_steps}
continuation            = {continuation}
constraint_algorithm    = lincs
constraints             = {constraints}
cutoff-scheme           = Verlet
ns_type                 = grid
nstlist                 = 10
rcoulomb                = {cutoff:.3f}
rvdw                    = {cutoff:.3f}
coulombtype             = PME
tcoupl                  = V-rescale
tc-grps                 = Protein Non-Protein
tau_t                   = 0.1 0.1
ref_t                   = {temperature:.3f} {temperature:.3f}{pcoupl_block}
pbc                     = xyz
gen_vel                 = {gen_vel}
gen_temp                = {temperature:.3f}
gen_seed                = {seed}
"""


def _production_mdp(nsteps: int, dt: float, temperature: float, pressure: float, constraints: str, cutoff: float, output_interval_steps: int, ensemble: str) -> str:
    """Return a GROMACS production MD MDP string.

    Inputs:
        nsteps: Number of production integration steps.
        dt: Integration timestep in ps.
        temperature: Target temperature in K.
        pressure: Target pressure in bar.
        constraints: Constraint mode.
        cutoff: Nonbonded cutoff in nm.
        output_interval_steps: Step interval for compressed coordinates, energy, and log output.
        ensemble: Production ensemble label.
    Outputs:
        MDP text.
    """

    pcoupl_block = "pcoupl                  = no" if ensemble == "NVT" else f"""pcoupl                  = Parrinello-Rahman
pcoupltype              = isotropic
tau_p                   = 2.0
ref_p                   = {pressure:.3f}
compressibility         = 4.5e-5"""
    return f"""integrator              = md
dt                      = {dt:.4f}
nsteps                  = {nsteps}
nstxout-compressed      = {output_interval_steps}
nstenergy               = {output_interval_steps}
nstlog                  = {output_interval_steps}
continuation            = yes
constraint_algorithm    = lincs
constraints             = {constraints}
cutoff-scheme           = Verlet
ns_type                 = grid
nstlist                 = 10
rcoulomb                = {cutoff:.3f}
rvdw                    = {cutoff:.3f}
coulombtype             = PME
tcoupl                  = V-rescale
tc-grps                 = Protein Non-Protein
tau_t                   = 0.1 0.1
ref_t                   = {temperature:.3f} {temperature:.3f}
{pcoupl_block}
pbc                     = xyz
gen_vel                 = no
"""


# End of file: writes concrete GROMACS MDP files and protocol manifests.
