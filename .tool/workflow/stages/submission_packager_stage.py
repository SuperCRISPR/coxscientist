from __future__ import annotations

import json
from zipfile import ZipFile

from project_tool.runtime.core.artifact_io import register_artifact, write_artifact
from project_tool.runtime.core.status import update_status
from project_tool.submission.package import package_submission_variants
from project_tool.workflow.base import StageResult, WorkflowStage


class SubmissionPackagerStage(WorkflowStage):
    """Package final CIF structures and agent log into competition output.zip.

    Args:
        None. The stage reads the active run context.

    Returns:
        A StageResult with package and manifest artifact paths.
    """

    name = "SubmissionPackagerAgent"
    stage_name = "SubmissionPackagerStage"
    next_agent = "DirectorAgent"

    def run(self, ctx, input_artifacts: list[str]) -> StageResult:
        """Create and audit the final competition submission package.

        Args:
            ctx: Active run context.
            input_artifacts: Optional upstream artifact paths.

        Returns:
            StageResult summarizing package readiness.
        """

        variant_summary = package_submission_variants(ctx.run_dir, dry_run=False)
        output_path = ctx.run_dir / variant_summary["relative_selected_package"]
        relative = output_path.relative_to(ctx.run_dir)
        package_record = register_artifact(ctx, "submission.package", str(relative), self.name)
        variant_records = []
        for item in variant_summary["policy_packages"]:
            variant_records.append(register_artifact(ctx, "submission.policy_package", item["relative_output_zip"], self.name).path)
        package_manifest = _inspect_package(output_path, variant_summary)
        manifest_record = write_artifact(
            ctx,
            "submission.manifest",
            "artifacts/submission/package_manifest.json",
            package_manifest,
            self.name,
        )
        update_status(ctx.status_path, submission_package=str(relative))
        return StageResult(
            status="succeeded",
            summary=f"Packaged submission variants and selected {relative}.",
            created_artifacts=[package_record.path, manifest_record.path, *variant_records],
            messages=["Competition submission package variants are ready."],
            next_actions=["Compare policy-specific packages before choosing an external submission."],
            metadata={"submission_package": str(relative), "variant_summary": variant_summary},
        )


def _inspect_package(output_path, variant_summary: dict) -> str:
    """Return a JSON manifest of ZIP members and variant package checks.

    Args:
        output_path: Selected compatibility ZIP path.
        variant_summary: Summary returned by the package builder.

    Returns:
        JSON manifest string.
    """

    with ZipFile(output_path) as archive:
        names = archive.namelist()
    conformers = [name for name in names if name.endswith(".cif")]
    payload = {
        "schema_version": "submission-package-manifest-v1",
        "output_zip": str(output_path),
        "member_count": len(names),
        "members": names,
        "conformer_count": len(conformers),
        "has_agent_log": "agent.log" in names,
        "flat_layout": all("/" not in name for name in names),
        "unexpected_members": [
            name for name in names if name != "agent.log" and not name.endswith(".cif")
        ],
        "selected_policy": variant_summary.get("selected_policy"),
        "selected_policy_reason": variant_summary.get("selected_policy_reason"),
        "selected_policy_package": variant_summary.get("relative_selected_policy_package"),
        "compatibility_copy_relation": variant_summary.get("compatibility_copy_relation"),
        "policy_ranking": variant_summary.get("policy_ranking", []),
        "policy_packages": variant_summary.get("policy_packages", []),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# End of file: submission packaging workflow stage.
