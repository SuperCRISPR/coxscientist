from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


TOOL_PACKAGE_NAME = "project_tool"
AGENT_PACKAGE_NAME = "project_agents"


def ensure_project_tool_loaded() -> ModuleType:
    """Load the physical `.tool` directory as the `project_tool` package."""
    existing = sys.modules.get(TOOL_PACKAGE_NAME)
    if existing is not None:
        return existing

    repo_root = Path(__file__).resolve().parents[1]
    package_dir = repo_root / ".tool"
    init_path = package_dir / "__init__.py"
    if not init_path.exists():
        raise ImportError(f"missing project tool package entrypoint: {init_path}")

    spec = importlib.util.spec_from_file_location(
        TOOL_PACKAGE_NAME,
        init_path,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load project tool package from {init_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[TOOL_PACKAGE_NAME] = module
    spec.loader.exec_module(module)
    return module


def ensure_project_agents_loaded() -> ModuleType:
    """Load the physical `.agents` directory as the `project_agents` package."""
    ensure_project_tool_loaded()
    existing = sys.modules.get(AGENT_PACKAGE_NAME)
    if existing is not None:
        return existing

    repo_root = Path(__file__).resolve().parents[1]
    package_dir = repo_root / ".agents"
    init_path = package_dir / "__init__.py"
    if not init_path.exists():
        raise ImportError(f"missing project Agent package entrypoint: {init_path}")

    spec = importlib.util.spec_from_file_location(
        AGENT_PACKAGE_NAME,
        init_path,
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load project Agent package from {init_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[AGENT_PACKAGE_NAME] = module
    spec.loader.exec_module(module)
    return module


def import_project_tool_module(module_name: str) -> ModuleType:
    """Import a module below the synthetic `project_tool` package."""
    ensure_project_tool_loaded()
    return importlib.import_module(f"{TOOL_PACKAGE_NAME}.{module_name}")


def import_project_agents_module(module_name: str) -> ModuleType:
    """Import a module below the synthetic `project_agents` package."""
    ensure_project_agents_loaded()
    return importlib.import_module(f"{AGENT_PACKAGE_NAME}.{module_name}")


# End of file: provides bridges for `.tool/` and `.agents/` synthetic packages.
