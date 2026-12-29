from __future__ import annotations

from project_agents.sdk import AgentSpec, build_sdk_agent_graph
from project_agents.engineering.engineering_manager_agent import engineering_manager_agent
from project_agents.engineering.gromacs_execution_agent import gromacs_execution_agent
from project_agents.engineering.md_protocol_agent import md_protocol_decision_agent
from project_agents.engineering.structure_engineering_agent import structure_engineering_agent
from project_agents.evaluation.evaluation_manager_agent import evaluation_manager_agent
from project_agents.evaluation.physical_evidence_agent import physical_evidence_agent
from project_agents.evaluation.reviewer_agent import reviewer_agent
from project_agents.evaluation.trajectory_analysis_agent import trajectory_analysis_agent
from project_agents.general_manager.general_manager_agent import general_manager_agent
from project_agents.reporting.reporter_agent import report_agent
from project_agents.reporting.reporting_manager_agent import reporting_manager_agent
from project_agents.requirements.requirement_agent import requirement_agent
from project_agents.requirements.requirements_manager_agent import requirements_manager_agent
from project_agents.research.research_agent import research_agent
from project_agents.research.research_manager_agent import research_manager_agent
from project_agents.strategy.active_learning_strategy_agent import active_learning_agent
from project_agents.strategy.literature_planner_agent import literature_planning_agent
from project_agents.strategy.method_selector_agent import method_strategy_agent
from project_agents.strategy.planner_agent import planning_agent
from project_agents.strategy.strategy_manager_agent import strategy_manager_agent


SDK_AGENT_REGISTRY = {
    spec.name: spec
    for spec in [
        general_manager_agent,
        requirements_manager_agent,
        requirement_agent,
        research_manager_agent,
        research_agent,
        strategy_manager_agent,
        method_strategy_agent,
        planning_agent,
        literature_planning_agent,
        active_learning_agent,
        engineering_manager_agent,
        structure_engineering_agent,
        md_protocol_decision_agent,
        gromacs_execution_agent,
        evaluation_manager_agent,
        trajectory_analysis_agent,
        physical_evidence_agent,
        reviewer_agent,
        reporting_manager_agent,
        report_agent,
    ]
}

SDK_AGENT_DEPARTMENTS = {
    name: spec.metadata.get("department", "unknown")
    for name, spec in SDK_AGENT_REGISTRY.items()
}

AGENT_REGISTRY = SDK_AGENT_REGISTRY
AGENT_DEPARTMENTS = SDK_AGENT_DEPARTMENTS


def get_agent_spec(name: str) -> AgentSpec:
    """Return a department-local SDK Agent declaration by name.

    Inputs:
        name: SDK Agent name.
    Outputs:
        AgentSpec for the requested Agent.
    """

    try:
        return SDK_AGENT_REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(SDK_AGENT_REGISTRY))
        raise ValueError(f"unknown SDK Agent {name}; known Agents: {known}") from exc


def build_agent(name: str):
    """Build a real OpenAI Agents SDK Agent by declaration name.

    Inputs:
        name: SDK Agent declaration name.
    Outputs:
        An `agents.Agent` instance when `openai-agents` is installed.
    """

    return build_sdk_agent_graph(SDK_AGENT_REGISTRY, name)


def get_department_managers() -> dict[str, AgentSpec]:
    """Return SDK Agent declarations marked as department managers.

    Inputs:
        None.
    Outputs:
        Mapping from Agent name to manager AgentSpec.
    """

    return {name: spec for name, spec in SDK_AGENT_REGISTRY.items() if spec.metadata.get("manager") is True}


__all__ = [
    "AGENT_DEPARTMENTS",
    "AGENT_REGISTRY",
    "AgentSpec",
    "SDK_AGENT_DEPARTMENTS",
    "SDK_AGENT_REGISTRY",
    "build_agent",
    "build_sdk_agent_graph",
    "get_department_managers",
    "get_agent_spec",
]


# End of file: central registry for department-local OpenAI Agents SDK declarations.
