from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EngineeringContext:
    """Runtime context available to engineering SDK tools.

    Inputs:
        run_dir: Path to the active run directory.
        run_id: Stable run identifier.
        department: Department name for audit routing.
        current_iteration: Optional active-learning iteration.
        task_metadata: Compact task metadata loaded from the run context.
        settings: Compact run settings loaded from the run context.
    Outputs:
        A typed context object passed to SDK tools through RunContextWrapper.
    """

    run_dir: str
    run_id: str
    department: str = "engineering"
    current_iteration: int | None = None
    task_metadata: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)


# End of file: context model for engineering department SDK tools.
