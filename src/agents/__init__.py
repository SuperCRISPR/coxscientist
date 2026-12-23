"""Agent implementations."""

from src.agents.coding_task_agent import CodingTaskAgent
from src.agents.evaluator_agent import EvaluatorAgent
from src.agents.iteration_agent import IterationAgent
from src.agents.literature_search_agent import LiteratureSearchAgent
from src.agents.literature_planner_agent import LiteraturePlannerAgent
from src.agents.method_selector_agent import MethodSelectorAgent
from src.agents.paper_reader_agent import PaperReaderAgent
from src.agents.planner_agent import PlannerAgent
from src.agents.reporter_agent import ReportWriterAgent
from src.agents.requirement_agent import RequirementAgent
from src.agents.reviewer_agent import ReviewerAgent
from src.agents.seed_literature_agent import SeedLiteratureAgent
from src.agents.structure_generator_agent import StructureGeneratorAgent
from src.agents.workflow_audit_agent import WorkflowAuditAgent

AGENT_REGISTRY = {
    RequirementAgent.name: RequirementAgent,
    SeedLiteratureAgent.name: SeedLiteratureAgent,
    LiteratureSearchAgent.name: LiteratureSearchAgent,
    PaperReaderAgent.name: PaperReaderAgent,
    MethodSelectorAgent.name: MethodSelectorAgent,
    PlannerAgent.name: PlannerAgent,
    LiteraturePlannerAgent.name: LiteraturePlannerAgent,
    CodingTaskAgent.name: CodingTaskAgent,
    StructureGeneratorAgent.name: StructureGeneratorAgent,
    EvaluatorAgent.name: EvaluatorAgent,
    IterationAgent.name: IterationAgent,
    ReviewerAgent.name: ReviewerAgent,
    ReportWriterAgent.name: ReportWriterAgent,
    WorkflowAuditAgent.name: WorkflowAuditAgent,
}
