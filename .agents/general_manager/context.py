from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GeneralManagerContext:
    """Runtime context available to General Manager SDK tools.

    Inputs:
        run_dir: Absolute run directory.
        run_id: Run identifier.
        department: Current department identifier.
        current_iteration: Optional active loop iteration.
        task_metadata: Parsed task metadata.
        settings: Current run settings.
    Outputs:
        Immutable context object passed through `RunContextWrapper`.
    """

    run_dir: str
    run_id: str
    department: str = "general_manager"
    current_iteration: int | None = None
    task_metadata: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    review_lessons: dict = field(default_factory=dict)


# End of file: context model for General Manager SDK tools and review lessons.
