from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request

from project_tool.runtime.core.progress import ProgressReporter, run_with_progress
from project_tool.runtime.core.run_context import RunContext
from project_tool.structure.mmcif import generate_baseline_mmcif
from project_tool.structure.mmcif import perturb_mmcif_coordinates
from project_tool.structure.af3 import inspect_af3_deployment, run_af3_inference, write_af3_input
from project_tool.training.boltz_adapter import inspect_boltz_checkpoint_usage
from project_tool.training.boltz_adapter import validate_adapter_checkpoint
from project_tool.training.local_training_contracts import validate_local_v_phi_model


BOLTZ2_CANONICAL_MOLS = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
]
BOLTZ2_WORKSPACE_RESERVED_MOLS = ["AUX", "CON", "NUL", "PRN"]
LEGACY_BOLTZ_POTENTIAL_ARG_FLAGS = {"--potential-model", "--potential-sha"}
BOLTZ_POTENTIAL_FLAG_ALIASES = {"--use_potentials", "--use-potentials"}


@dataclass(frozen=True)
class GeneratedStructure:
    cif_text: str
    generator: str
    dry_run_baseline: bool
    parameters: dict = field(default_factory=dict)


class StructureBackend:
    name = "base"

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        raise NotImplementedError


class BaselineBackend(StructureBackend):
    name = "baseline"

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        strength = float(settings.get("diversification_strength", 1.0))
        cif = generate_baseline_mmcif(problem_id, sequence, conformer_id + int(strength * 10))
        return GeneratedStructure(
            cif_text=cif,
            generator="deterministic_ca_backbone_baseline",
            dry_run_baseline=True,
            parameters={"diversification_strength": strength},
        )


class ESMFoldBackend(StructureBackend):
    name = "esmfold"

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        command = settings.get("esmfold_command") or os.environ.get("ESMFOLD_COMMAND")
        if not command:
            raise RuntimeError("ESMFOLD_COMMAND is not set; install/configure a local ESMFold runner or use --generator-backend baseline")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fasta = tmp_path / f"{problem_id}_conf{conformer_id}.fasta"
            output_dir = tmp_path / "out"
            output_dir.mkdir()
            fasta.write_text(f">{problem_id}_conf{conformer_id}\n{sequence}\n", encoding="utf-8")
            subprocess.run(
                [command, "--fasta", str(fasta), "--output-dir", str(output_dir), "--seed", str(seed)],
                check=True,
                capture_output=True,
                text=True,
            )
            candidates = sorted(output_dir.glob("*.cif"))
            if not candidates:
                raise FileNotFoundError(f"ESMFold command completed but produced no .cif in {output_dir}")
            cif = candidates[0].read_text(encoding="utf-8")
        return GeneratedStructure(
            cif_text=cif,
            generator="external_esmfold_command",
            dry_run_baseline=False,
            parameters={"command": command, "seed": seed},
        )


class AlphaFoldDBBackend(StructureBackend):
    name = "afdb"

    def __init__(self) -> None:
        self.fallback = BaselineBackend()

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        accession = _afdb_accession(problem_id, settings)
        if not accession:
            generated = self.fallback.generate(problem_id, sequence, conformer_id, seed, settings)
            return GeneratedStructure(
                cif_text=generated.cif_text,
                generator="afdb_missing_accession_fallback_baseline",
                dry_run_baseline=True,
                parameters={**generated.parameters, "fallback_reason": "missing AFDB accession mapping"},
            )
        try:
            cif, metadata = _download_afdb_cif(accession, settings)
        except Exception as exc:
            generated = self.fallback.generate(problem_id, sequence, conformer_id, seed, settings)
            return GeneratedStructure(
                cif_text=generated.cif_text,
                generator="afdb_download_failed_fallback_baseline",
                dry_run_baseline=True,
                parameters={**generated.parameters, "accession": accession, "fallback_reason": f"{type(exc).__name__}: {exc}"},
            )
        strength = float(settings.get("diversification_strength", 1.0))
        perturbed = perturb_mmcif_coordinates(cif, conformer_id=conformer_id, strength=strength)
        return GeneratedStructure(
            cif_text=perturbed,
            generator="alphafold_db_initial_model",
            dry_run_baseline=False,
            parameters={
                "accession": accession,
                "seed": seed,
                "diversification_strength": strength,
                **metadata,
            },
        )


class AlphaFold3Backend(StructureBackend):
    name = "af3"

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        status = inspect_af3_deployment(settings)
        if status.blockers:
            raise RuntimeError("AF3 backend is not ready for production inference: " + "; ".join(status.blockers))
        input_path = write_af3_input(problem_id, sequence, conformer_id, seed, settings)
        output_path = run_af3_inference(input_path, settings)
        cif = output_path.read_text(encoding="utf-8")
        return GeneratedStructure(
            cif_text=cif,
            generator="alphafold3_inference_backend",
            dry_run_baseline=False,
            parameters={
                "input_path": str(input_path),
                "output_path": str(output_path),
                "source_commit": status.source_commit,
                "docker_image": status.docker_image,
                "seed": seed,
            },
        )


class BoltzBackend(StructureBackend):
    name = "boltz"

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        status = inspect_boltz_deployment(settings)
        if status["blockers"]:
            raise RuntimeError("Boltz backend is not ready for production inference: " + "; ".join(status["blockers"]))

        cache_dir = Path(status["cache_dir"])
        command = status["command"]
        sampling_steps = int(settings.get("boltz_sampling_steps", 200))
        diffusion_samples = int(settings.get("boltz_diffusion_samples", 1))
        recycling_steps = int(settings.get("boltz_recycling_steps", 3))
        step_scale = settings.get("boltz_step_scale")
        max_parallel_samples = int(settings.get("boltz_max_parallel_samples", max(1, diffusion_samples)))
        num_workers = int(settings.get("boltz_num_workers", 2))
        preprocessing_threads = int(settings.get("boltz_preprocessing_threads", 1))
        devices = int(settings.get("boltz_devices", 1))
        accelerator = str(settings.get("boltz_accelerator", "gpu"))
        timeout_seconds = int(settings.get("boltz_timeout_seconds", 3600))
        use_msa_server = bool(settings.get("boltz_use_msa_server", False))
        checkpoint = settings.get("boltz_checkpoint_path")
        local_adapter_checkpoint = settings.get("boltz_adapter_checkpoint_path") or settings.get("boltz_local_adapter_policy_path")
        use_potentials = bool(settings.get("boltz_use_potentials", False))
        v_phi_model_path = settings.get("v_phi_model_path")
        v_phi_model_sha256 = settings.get("v_phi_model_sha256")
        v_phi_model_validation = None
        potential_args = settings.get("boltz_potential_args")
        potential_args_passed = []
        potential_args_ignored = []
        target_manifold_regions = (
            settings.get("target_manifold_regions")
            or settings.get("boltz_target_manifold_regions")
            or settings.get("planned_target_manifold_regions")
            or {}
        )
        hook_status = "not_requested"
        msa_mode = "server" if use_msa_server else "empty"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / f"{problem_id}_conf{conformer_id}.fasta"
            output_root = tmp_path / "out"
            output_root.mkdir(parents=True, exist_ok=True)
            fasta_header = ">A|protein\n" if use_msa_server else ">A|protein|empty\n"
            input_path.write_text(f"{fasta_header}{sequence}\n", encoding="utf-8")

            cmd = [
                command,
                "predict",
                str(input_path),
                "--out_dir",
                str(output_root),
                "--cache",
                str(cache_dir),
                "--model",
                "boltz2",
                "--accelerator",
                accelerator,
                "--devices",
                str(devices),
                "--recycling_steps",
                str(recycling_steps),
                "--sampling_steps",
                str(sampling_steps),
                "--diffusion_samples",
                str(diffusion_samples),
                "--max_parallel_samples",
                str(max_parallel_samples),
                "--num_workers",
                str(num_workers),
                "--preprocessing-threads",
                str(preprocessing_threads),
                "--output_format",
                "mmcif",
                "--seed",
                str(seed),
                "--override",
            ]
            if step_scale is not None:
                cmd.extend(["--step_scale", str(step_scale)])
            local_adapter_usage = None
            if local_adapter_checkpoint:
                local_adapter_usage = inspect_boltz_checkpoint_usage(
                    local_adapter_checkpoint,
                    expected_sha256=settings.get("boltz_adapter_checkpoint_sha256") or settings.get("boltz_local_adapter_policy_sha256"),
                    run_dir=_run_dir_from_settings(settings),
                )
            checkpoint_usage = None
            checkpoint_path = None
            if checkpoint:
                expected_checkpoint_sha256 = settings.get("boltz_checkpoint_sha256")
                run_dir = _run_dir_from_settings(settings)
                checkpoint_usage = inspect_boltz_checkpoint_usage(
                    checkpoint,
                    expected_sha256=expected_checkpoint_sha256,
                    run_dir=run_dir,
                )
                checkpoint_validation = checkpoint_usage.get("validation", {})
                if not checkpoint_validation.get("valid"):
                    raise FileNotFoundError(
                        "configured Boltz checkpoint is not locally usable: "
                        + str(checkpoint_validation.get("blocker"))
                    )
                if not checkpoint_usage.get("boltz_predict_checkpoint_arg_allowed"):
                    raise RuntimeError(
                        "configured Boltz checkpoint cannot be passed to `boltz predict --checkpoint`: "
                        + str(checkpoint_usage.get("blocker"))
                    )
                checkpoint_path = Path(str(checkpoint_validation["resolved_path"]))
                checkpoint_sha256 = checkpoint_validation.get("sha256")
                cmd.extend(["--checkpoint", str(checkpoint_path)])
            else:
                checkpoint_sha256 = None
            custom_v_phi_direct_backend_supported = bool(settings.get("boltz_custom_v_phi_potential_supported", False))
            if use_potentials:
                cmd.append("--use_potentials")
                if v_phi_model_path:
                    v_phi_path = Path(str(v_phi_model_path)).expanduser()
                    v_phi_model_validation = validate_local_v_phi_model(v_phi_path, expected_sha256=str(v_phi_model_sha256) if v_phi_model_sha256 else None)
                if potential_args:
                    formatted_args = str(potential_args).format(
                        model_path=str((v_phi_model_validation or {}).get("resolved_path") or v_phi_model_path or ""),
                        model_sha256=str((v_phi_model_validation or {}).get("sha256") or v_phi_model_sha256 or ""),
                        checkpoint_path=str(checkpoint_path or ""),
                    )
                    potential_args_passed, potential_args_ignored = _filter_standard_boltz_potential_args(formatted_args)
                    if potential_args_passed and v_phi_model_path and not (v_phi_model_validation or {}).get("valid"):
                        raise FileNotFoundError(
                            "configured V_phi model is not locally usable: "
                            + str((v_phi_model_validation or {}).get("blocker"))
                        )
                    if potential_args_passed:
                        hook_status = "trained_and_used"
                        cmd.extend(potential_args_passed)
                    else:
                        hook_status = "hook_requested_but_backend_unsupported" if v_phi_model_path else "enabled_untrained"
                else:
                    hook_status = "hook_requested_but_backend_unsupported" if v_phi_model_path else "enabled_untrained"
                if v_phi_model_path and not custom_v_phi_direct_backend_supported:
                    hook_status = "trained_workflow_side_only_builtin_potentials_enabled"
            elif v_phi_model_path:
                hook_status = "trained_workflow_side_only"
            if use_msa_server:
                cmd.append("--use_msa_server")
                server_url = settings.get("boltz_msa_server_url")
                if server_url:
                    cmd.extend(["--msa_server_url", str(server_url)])
            if bool(settings.get("boltz_no_kernels", False)):
                cmd.append("--no_kernels")

            env = os.environ.copy()
            env["BOLTZ_CACHE"] = str(cache_dir)
            env.setdefault("HF_HOME", str(Path(settings.get("hf_home", ".cache/huggingface")).resolve()))
            cuda_library_path = _boltz_cuda_library_path()
            if cuda_library_path:
                existing_library_path = env.get("LD_LIBRARY_PATH", "")
                env["PROJECT_CUDA13_LIBRARY_PATH"] = cuda_library_path
                env["LD_LIBRARY_PATH"] = (
                    f"{cuda_library_path}:{existing_library_path}"
                    if existing_library_path
                    else cuda_library_path
                )
            reporter = _progress_reporter_from_settings(settings, "StructureGeneratorAgent")
            log_path = _boltz_predict_log_path(settings, output_root, problem_id, conformer_id)
            if reporter:
                returncode = run_with_progress(
                    cmd,
                    cwd=tmp_path,
                    env=env,
                    reporter=reporter,
                    stage_step=f"boltz_predict:{problem_id}_conf{conformer_id}",
                    timeout=timeout_seconds,
                    log_path=log_path,
                )
            else:
                result = subprocess.run(
                    cmd,
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=timeout_seconds,
                    env=env,
                )
                log_path.write_text(result.stdout or "", encoding="utf-8")
                returncode = result.returncode
            if returncode != 0:
                log_tail = _tail_file(log_path)
                output_summary = _summarize_boltz_output(output_root)
                raise RuntimeError(
                    f"Boltz prediction failed with exit code {returncode}; "
                    f"log_path={log_path}; output_summary={output_summary}; log_tail={log_tail}"
                )

            prediction_dir = output_root / f"boltz_results_{input_path.stem}" / "predictions" / input_path.stem
            candidates = sorted(prediction_dir.glob("*.cif"))
            if not candidates:
                candidates = _find_boltz_prediction_candidates(output_root)
            if not candidates:
                log_tail = _tail_file(log_path)
                output_summary = _summarize_boltz_output(output_root)
                raise FileNotFoundError(
                    "Boltz completed but produced no CIF files. "
                    f"expected_dir={prediction_dir}; output_summary={output_summary}; "
                    f"log_tail={log_tail}"
                )
            best = _select_boltz_prediction(candidates)
            cif = best.read_text(encoding="utf-8")

        return GeneratedStructure(
            cif_text=cif,
            generator="boltz2_local_inference",
            dry_run_baseline=False,
            parameters={
                "seed": seed,
                "cache_dir": str(cache_dir),
                "sampling_steps": sampling_steps,
                "diffusion_samples": diffusion_samples,
                "recycling_steps": recycling_steps,
                "step_scale": step_scale,
                "max_parallel_samples": max_parallel_samples,
                "use_msa_server": use_msa_server,
                "msa_mode": msa_mode,
                "checkpoint_path": checkpoint,
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_usage": checkpoint_usage,
                "checkpoint_arg_passed": bool(checkpoint),
                "local_adapter_policy_path": local_adapter_checkpoint,
                "local_adapter_checkpoint_usage": local_adapter_usage,
                "use_potentials": use_potentials,
                "v_phi_model_path": v_phi_model_path,
                "v_phi_model_sha256": v_phi_model_sha256,
                "v_phi_model_validation": v_phi_model_validation,
                "potential_args": potential_args,
                "potential_args_passed": potential_args_passed,
                "potential_args_ignored": potential_args_ignored,
                "boltz_builtin_potentials_arg_passed": bool(use_potentials),
                "v_phi_hook_status": hook_status,
                "v_phi_backend_contract": _v_phi_backend_contract(
                    use_potentials=use_potentials,
                    v_phi_model_path=v_phi_model_path,
                    custom_v_phi_direct_backend_supported=custom_v_phi_direct_backend_supported,
                    hook_status=hook_status,
                    potential_args_passed=potential_args_passed,
                    potential_args_ignored=potential_args_ignored,
                ),
                "target_manifold_regions": _target_manifold_generation_summary(target_manifold_regions),
                "deployment_warnings": status.get("warnings", []),
            },
        )


def build_structure_backend(name: str) -> StructureBackend:
    if name == "baseline":
        return BaselineBackend()
    if name == "esmfold":
        return ESMFoldBackend()
    if name == "afdb":
        return AlphaFoldDBBackend()
    if name == "af3":
        return AlphaFold3Backend()
    if name == "boltz":
        return BoltzBackend()
    raise ValueError(f"unknown generator backend {name}; expected baseline, esmfold, afdb, af3, or boltz")


def _filter_standard_boltz_potential_args(formatted_args: str) -> tuple[list[str], list[str]]:
    """Remove legacy V_phi-only args unsupported by the standard Boltz CLI.

    Args:
        formatted_args: Already formatted potential argument string.

    Returns:
        Tuple of `(args_to_pass, args_ignored)` after compatibility filtering.
    """

    tokens = shlex.split(formatted_args)
    passed = []
    ignored = []
    skip_next = False
    for index, token in enumerate(tokens):
        if skip_next:
            ignored.append(token)
            skip_next = False
            continue
        if token in BOLTZ_POTENTIAL_FLAG_ALIASES:
            ignored.append(token)
            continue
        if token in LEGACY_BOLTZ_POTENTIAL_ARG_FLAGS:
            ignored.append(token)
            skip_next = index + 1 < len(tokens)
            continue
        if any(token.startswith(f"{flag}=") for flag in LEGACY_BOLTZ_POTENTIAL_ARG_FLAGS):
            ignored.append(token)
            continue
        passed.append(token)
    return passed, ignored


def _v_phi_backend_contract(
    *,
    use_potentials: bool,
    v_phi_model_path: str | None,
    custom_v_phi_direct_backend_supported: bool,
    hook_status: str,
    potential_args_passed: list[str],
    potential_args_ignored: list[str],
) -> dict:
    """Describe the truthful V_phi/Boltz backend integration contract.

    Args:
        use_potentials: Whether standard Boltz builtin potentials were requested.
        v_phi_model_path: Optional repo-local V_phi model path.
        custom_v_phi_direct_backend_supported: Whether the configured backend
            explicitly supports direct custom V_phi model consumption.
        hook_status: Computed hook status for the current prediction.
        potential_args_passed: Standard Boltz CLI potential args passed through.
        potential_args_ignored: Legacy or duplicate potential args filtered out.

    Returns:
        Serializable contract that separates builtin Boltz potentials from
        workflow-side V_phi use.
    """

    custom_model_requested = bool(v_phi_model_path)
    custom_model_consumed = bool(custom_model_requested and custom_v_phi_direct_backend_supported and hook_status == "trained_and_used")
    return {
        "standard_boltz_builtin_potentials_enabled": bool(use_potentials),
        "standard_boltz_custom_v_phi_model_supported": bool(custom_v_phi_direct_backend_supported),
        "custom_v_phi_model_requested": custom_model_requested,
        "custom_v_phi_model_file_consumed_by_boltz": custom_model_consumed,
        "custom_v_phi_direct_status": hook_status,
        "potential_args_passed": list(potential_args_passed),
        "potential_args_ignored": list(potential_args_ignored),
        "workflow_side_effective_mechanisms": [
            "generation_time_rerank_rejection_policy",
            "target_manifold_schedule_metadata",
            "learning_update_provenance",
        ],
        "truthfulness_note": (
            "Standard Boltz CLI --use_potentials enables builtin Boltz potentials only; "
            "it does not load this repo-local V_phi model file as a custom external potential."
        ),
    }


def inspect_boltz_deployment(settings: dict) -> dict:
    """Inspect local Boltz runtime readiness for production inference.

    Args:
        settings: Run settings containing optional Boltz command/cache fields.

    Returns:
        Serializable deployment status with blockers and file metadata.
    """
    cache_dir = Path(settings.get("boltz_cache_dir") or os.environ.get("BOLTZ_CACHE") or ".cache/boltz").expanduser().resolve()
    command = str(settings.get("boltz_command") or os.environ.get("BOLTZ_COMMAND") or _default_boltz_command())
    required = ["mols.tar", "boltz2_conf.ckpt", "boltz2_aff.ckpt"]
    files = {}
    blockers = []
    warnings = []

    if not command or not Path(command).exists() and shutil.which(command) is None:
        blockers.append("Boltz command is missing; install `boltz[cuda]` in the project .venv or set `--boltz-command`.")

    if not cache_dir.exists():
        blockers.append(f"Boltz cache directory does not exist: {cache_dir}")
    else:
        for name in required:
            path = cache_dir / name
            files[name] = {"exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else 0, "path": str(path)}
            if not path.exists() or path.stat().st_size == 0:
                blockers.append(f"missing Boltz cache file: {path}")
        mols_dir = cache_dir / "mols"
        files["mols"] = {"exists": mols_dir.exists(), "path": str(mols_dir)}
        if not mols_dir.exists():
            blockers.append(f"missing extracted Boltz molecule directory: {mols_dir}")
        else:
            canonical_missing = [
                token for token in BOLTZ2_CANONICAL_MOLS if not (mols_dir / f"{token}.pkl").exists()
            ]
            reserved_missing = [
                token for token in BOLTZ2_WORKSPACE_RESERVED_MOLS if not (mols_dir / f"{token}.pkl").exists()
            ]
            files["mols"]["file_count"] = len(list(mols_dir.glob("*.pkl")))
            files["mols"]["canonical_missing"] = canonical_missing
            files["mols"]["reserved_name_missing"] = reserved_missing
            if canonical_missing:
                blockers.append("missing required Boltz-2 canonical protein CCD files: " + ", ".join(canonical_missing))
            if reserved_missing:
                warnings.append(
                    "Boltz CCD files with Windows-reserved names are absent on this NTFS/FUSE workspace: "
                    + ", ".join(reserved_missing)
                    + ". Protein-only prediction remains supported; inputs explicitly using these CCD ligand codes will fail."
                )

    return {
        "backend": "boltz",
        "ready": not blockers,
        "blockers": blockers,
        "warnings": warnings,
        "command": command,
        "cache_dir": str(cache_dir),
        "files": files,
    }


def _progress_reporter_from_settings(settings: dict, agent_name: str) -> ProgressReporter | None:
    """Build a progress reporter when stage context is embedded in settings.

    Args:
        settings: Run settings with private progress keys.
        agent_name: Agent name to report.

    Returns:
        ProgressReporter or None when context is unavailable.
    """

    run_id = settings.get("_progress_run_id")
    repo_root = settings.get("_progress_repo_root")
    if not run_id or not repo_root:
        return None
    return ProgressReporter(
        RunContext(run_id=str(run_id), repo_root=Path(str(repo_root))),
        agent_name,
        int(settings.get("_progress_iteration", settings.get("current_iteration", 1))),
    )


def _run_dir_from_settings(settings: dict) -> Path | None:
    """Return the active run directory when progress context is available.

    Args:
        settings: Run settings with private progress keys.

    Returns:
        Run directory path, or None when unavailable.
    """

    run_id = settings.get("_progress_run_id")
    repo_root = settings.get("_progress_repo_root")
    if not run_id or not repo_root:
        return None
    return Path(str(repo_root)) / "runs" / str(run_id)


def _boltz_predict_log_path(settings: dict, fallback_output_root: Path, problem_id: str, conformer_id: int) -> Path:
    """Return a durable Boltz prediction log path when run context exists.

    Args:
        settings: Generation settings with optional progress run context.
        fallback_output_root: Temporary Boltz output root used without context.
        problem_id: Problem identifier.
        conformer_id: Conformer identifier.

    Returns:
        Path for combined Boltz stdout/stderr.
    """

    run_dir = _run_dir_from_settings(settings)
    if run_dir:
        iteration = int(settings.get("_progress_iteration", settings.get("current_iteration", 0)) or 0)
        log_dir = run_dir / f"artifacts/experiments/iter_{iteration:03d}/logs"
    else:
        log_dir = fallback_output_root
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{problem_id}_conf{conformer_id}_boltz_predict.log"


def _target_manifold_generation_summary(target_manifold_regions: object) -> dict:
    """Build compact target-manifold provenance for Boltz generation output.

    Args:
        target_manifold_regions: Target-manifold payload from run settings.

    Returns:
        Compact serializable summary for generated-structure provenance.
    """

    if not isinstance(target_manifold_regions, dict):
        return {}
    encoding = target_manifold_regions.get("encoding_summary", {})
    coverage = target_manifold_regions.get("coverage_summary", {})
    regions = target_manifold_regions.get("regions", [])
    return {
        "schema_version": target_manifold_regions.get("schema_version"),
        "iteration": target_manifold_regions.get("iteration"),
        "phase": target_manifold_regions.get("phase"),
        "region_count": target_manifold_regions.get("region_count"),
        "region_ids": [
            str(region.get("region_id"))
            for region in regions
            if isinstance(region, dict)
        ],
        "condition_mode_counts": (
            encoding.get("condition_mode_counts", {})
            if isinstance(encoding, dict)
            else {}
        ),
        "coverage_delta": (
            coverage.get("md_coverage_fraction_delta")
            if isinstance(coverage, dict)
            else None
        ),
        "passed_to_generation_settings": True,
    }


def _default_boltz_command() -> str:
    """Return the Boltz executable path associated with the active interpreter.

    Returns:
        Absolute executable path when available, otherwise `boltz`.
    """
    candidate = Path(sys.executable).resolve().parent / "boltz"
    if candidate.exists():
        return str(candidate)
    found = shutil.which("boltz")
    return found or "boltz"


def _select_boltz_prediction(candidates: list[Path]) -> Path:
    """Choose the top-ranked Boltz CIF output.

    Args:
        candidates: Prediction CIF files emitted by Boltz.

    Returns:
        The rank-0 CIF if present, otherwise the first sorted CIF.
    """
    for candidate in candidates:
        if candidate.name.endswith("_model_0.cif"):
            return candidate
    return candidates[0]


def _find_boltz_prediction_candidates(output_root: Path) -> list[Path]:
    """Find Boltz CIF outputs without assuming one CLI layout.

    Args:
        output_root: Boltz output directory passed to `--out_dir`.

    Returns:
        Sorted CIF paths produced anywhere below the output directory.
    """
    return sorted(output_root.glob("**/*.cif"))


def _tail_text(value: str | bytes | None, limit: int = 2000) -> str:
    """Return a short text tail for subprocess diagnostic output.

    Args:
        value: Subprocess stdout or stderr captured as text, bytes, or `None`.
        limit: Maximum number of trailing characters to return.

    Returns:
        Decoded and truncated diagnostic text.
    """
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[-limit:]
    return value[-limit:]


def _tail_file(path: Path, limit: int = 4000) -> str:
    """Return a bounded tail from a diagnostic file.

    Args:
        path: File to read.
        limit: Maximum trailing characters.

    Returns:
        Text tail, or a diagnostic placeholder when unavailable.
    """

    try:
        if not path.exists():
            return f"<missing log file: {path}>"
        return path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError as exc:
        return f"<failed to read log file {path}: {type(exc).__name__}: {exc}>"


def _file_sha256(path: Path) -> str:
    """Compute the sha256 digest of a file.

    Args:
        path: File path.

    Returns:
        Hexadecimal sha256 string.
    """

    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _boltz_cuda_library_path() -> str:
    """Return project-local CUDA library paths needed by Boltz/PyTorch.

    Returns:
        Colon-separated existing library directories under the active `.venv`.
    """
    candidates = [
        Path(sys.executable).resolve().parents[1] / "lib" / "python3.10" / "site-packages" / "nvidia" / "cu13" / "lib",
        Path(sys.executable).resolve().parents[1] / "lib",
    ]
    return ":".join(str(path) for path in candidates if path.exists())


def _summarize_boltz_output(output_root: Path) -> dict:
    """Summarize Boltz output files for diagnostics.

    Args:
        output_root: Boltz output directory passed to `--out_dir`.

    Returns:
        Small serializable summary of produced files and manifests.
    """
    files = []
    manifests = []
    for path in sorted(output_root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(output_root))
        files.append({"path": rel, "size_bytes": path.stat().st_size})
        if path.name == "manifest.json":
            manifests.append({"path": rel, "text": path.read_text(encoding="utf-8", errors="replace")[:1000]})
        if len(files) >= 25:
            break
    return {"files": files, "manifests": manifests}


def _afdb_accession(problem_id: str, settings: dict) -> str | None:
    mapping = settings.get("afdb_accession_map") or {}
    path = settings.get("afdb_accession_map_path") or os.environ.get("AFDB_ACCESSION_MAP")
    if path:
        candidate = Path(path)
        if candidate.exists():
            mapping = json.loads(candidate.read_text(encoding="utf-8"))
        else:
            try:
                mapping = json.loads(path)
            except json.JSONDecodeError:
                mapping = mapping or {}
    accession = mapping.get(problem_id) or mapping.get(str(problem_id))
    return str(accession) if accession else None


def _download_afdb_cif(accession: str, settings: dict) -> tuple[str, dict]:
    cache_dir = Path(settings.get("afdb_cache_dir") or ".cache/afdb")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{accession}.cif"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8"), {"source": "cache", "cache_path": str(cache_path)}

    metadata_url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
    timeout = int(settings.get("afdb_timeout_seconds", 30))
    with urllib.request.urlopen(metadata_url, timeout=timeout) as response:
        metadata_payload = json.loads(response.read().decode("utf-8"))
    if not metadata_payload:
        raise FileNotFoundError(f"no AlphaFold DB prediction metadata for {accession}")
    first = metadata_payload[0]
    cif_url = first.get("cifUrl") or first.get("modelCifUrl") or f"https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v4.cif"
    with urllib.request.urlopen(cif_url, timeout=timeout) as response:
        raw = response.read()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    cif = raw.decode("utf-8", errors="replace")
    cache_path.write_text(cif, encoding="utf-8")
    return cif, {
        "source": "alphafold_db",
        "metadata_url": metadata_url,
        "cif_url": cif_url,
        "cache_path": str(cache_path),
        "entry_id": first.get("entryId"),
        "uniprot_accession": first.get("uniprotAccession") or accession,
    }
