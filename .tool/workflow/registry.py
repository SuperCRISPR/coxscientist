from __future__ import annotations

from project_tool.runtime.llm.runtime import LLMRuntime
from project_tool.workflow.base import WorkflowStage
from project_tool.workflow.stages import (
    ActiveLearningStrategyStage,
    BoltzFineTuneStage,
    CodingTaskStage,
    ConformationEvidenceStage,
    ConvergenceAnalysisStage,
    DatasetBuilderStage,
    EvaluatorStage,
    GeneralManagerStage,
    GromacsJobStage,
    HistoricalMDTrajectoryReviewStage,
    IterationStage,
    KnowledgeCuratorStage,
    LiteraturePlannerStage,
    LiteratureSearchStage,
    MDAnalysisStage,
    MDProtocolStage,
    MethodSelectorStage,
    PaperReaderStage,
    PhysicalLabelStage,
    PlannerStage,
    ReferenceRepoStage,
    ReportWriterStage,
    RequirementStage,
    ReviewerStage,
    SeedLiteratureStage,
    StrategyRevisionStage,
    StructureGeneratorStage,
    SubmissionPackagerStage,
    TrajectoryAnalysisStage,
    VPhiPotentialStage,
    WorkflowAuditStage,
)


DEFAULT_STAGE_SEQUENCE = [
    "RequirementAgent",
    "PlannerAgent",
    "ReviewerAgent",
    "ReportWriterAgent",
    "KnowledgeCuratorAgent",
]

PIPELINES = {
    "planning": DEFAULT_STAGE_SEQUENCE,
    "structure": [
        "RequirementAgent",
        "PlannerAgent",
        "CodingTaskAgent",
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "ReviewerAgent",
        "ReportWriterAgent",
        "KnowledgeCuratorAgent",
    ],
    "trace_literature": [
        "RequirementAgent",
        "SeedLiteratureAgent",
        "PlannerAgent",
        "LiteraturePlannerAgent",
        "CodingTaskAgent",
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
        "SubmissionPackagerAgent",
        "KnowledgeCuratorAgent",
    ],
    "real_research_v1": [
        "RequirementAgent",
        "LiteratureSearchAgent",
        "PaperReaderAgent",
        "MethodSelectorAgent",
        "PlannerAgent",
        "CodingTaskAgent",
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "IterationAgent",
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
        "SubmissionPackagerAgent",
        "KnowledgeCuratorAgent",
    ],
    "active_md_research_v1": [
        "RequirementAgent",
        "LiteratureSearchAgent",
        "PaperReaderAgent",
        "MethodSelectorAgent",
        "PlannerAgent",
        "CodingTaskAgent",
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "ActiveLearningStrategyAgent",
        "MDProtocolAgent",
        "GromacsJobAgent",
        "MDAnalysisAgent",
        "TrajectoryAnalysisAgent",
        "PhysicalLabelAgent",
        "ConformationEvidenceAgent",
        "DatasetBuilderAgent",
        "BoltzFineTuneAgent",
        "VPhiPotentialAgent",
        "ConvergenceAnalysisAgent",
        "StrategyRevisionAgent",
        "IterationAgent",
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
        "SubmissionPackagerAgent",
        "KnowledgeCuratorAgent",
    ],
    "autonomous_research_v1": [
        "GeneralManagerAgent",
        "RequirementAgent",
        "LiteratureSearchAgent",
        "PaperReaderAgent",
        "ReferenceRepoAgent",
        "MethodSelectorAgent",
        "PlannerAgent",
        "CodingTaskAgent",
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "ActiveLearningStrategyAgent",
        "MDProtocolAgent",
        "GromacsJobAgent",
        "MDAnalysisAgent",
        "TrajectoryAnalysisAgent",
        "PhysicalLabelAgent",
        "ConformationEvidenceAgent",
        "DatasetBuilderAgent",
        "BoltzFineTuneAgent",
        "VPhiPotentialAgent",
        "ConvergenceAnalysisAgent",
        "StrategyRevisionAgent",
        "IterationAgent",
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
        "SubmissionPackagerAgent",
        "KnowledgeCuratorAgent",
    ],
}

STAGE_REGISTRY: dict[str, type[WorkflowStage]] = {
    GeneralManagerStage.name: GeneralManagerStage,
    RequirementStage.name: RequirementStage,
    SeedLiteratureStage.name: SeedLiteratureStage,
    LiteratureSearchStage.name: LiteratureSearchStage,
    PaperReaderStage.name: PaperReaderStage,
    ReferenceRepoStage.name: ReferenceRepoStage,
    MethodSelectorStage.name: MethodSelectorStage,
    ActiveLearningStrategyStage.name: ActiveLearningStrategyStage,
    PlannerStage.name: PlannerStage,
    LiteraturePlannerStage.name: LiteraturePlannerStage,
    CodingTaskStage.name: CodingTaskStage,
    StructureGeneratorStage.name: StructureGeneratorStage,
    DatasetBuilderStage.name: DatasetBuilderStage,
    BoltzFineTuneStage.name: BoltzFineTuneStage,
    ConformationEvidenceStage.name: ConformationEvidenceStage,
    MDProtocolStage.name: MDProtocolStage,
    GromacsJobStage.name: GromacsJobStage,
    HistoricalMDTrajectoryReviewStage.name: HistoricalMDTrajectoryReviewStage,
    EvaluatorStage.name: EvaluatorStage,
    MDAnalysisStage.name: MDAnalysisStage,
    TrajectoryAnalysisStage.name: TrajectoryAnalysisStage,
    PhysicalLabelStage.name: PhysicalLabelStage,
    VPhiPotentialStage.name: VPhiPotentialStage,
    ConvergenceAnalysisStage.name: ConvergenceAnalysisStage,
    StrategyRevisionStage.name: StrategyRevisionStage,
    IterationStage.name: IterationStage,
    ReviewerStage.name: ReviewerStage,
    ReportWriterStage.name: ReportWriterStage,
    WorkflowAuditStage.name: WorkflowAuditStage,
    KnowledgeCuratorStage.name: KnowledgeCuratorStage,
    SubmissionPackagerStage.name: SubmissionPackagerStage,
}

STAGE_DEPARTMENTS = {
    "GeneralManagerAgent": "general_manager",
    "RequirementAgent": "requirements",
    "SeedLiteratureAgent": "research",
    "LiteratureSearchAgent": "research",
    "PaperReaderAgent": "research",
    "ReferenceRepoAgent": "research",
    "MethodSelectorAgent": "strategy",
    "ActiveLearningStrategyAgent": "strategy",
    "PlannerAgent": "strategy",
    "LiteraturePlannerAgent": "strategy",
    "CodingTaskAgent": "engineering",
    "StructureGeneratorAgent": "engineering",
    "DatasetBuilderAgent": "engineering",
    "BoltzFineTuneAgent": "engineering",
    "MDProtocolAgent": "engineering",
    "GromacsJobAgent": "engineering",
    "HistoricalMDTrajectoryReviewAgent": "evaluation",
    "EvaluatorAgent": "evaluation",
    "MDAnalysisAgent": "evaluation",
    "TrajectoryAnalysisAgent": "evaluation",
    "PhysicalLabelAgent": "evaluation",
    "ConformationEvidenceAgent": "evaluation",
    "VPhiPotentialAgent": "evaluation",
    "ConvergenceAnalysisAgent": "evaluation",
    "StrategyRevisionAgent": "strategy",
    "IterationAgent": "evaluation",
    "ReviewerAgent": "evaluation",
    "ReportWriterAgent": "reporting",
    "WorkflowAuditAgent": "reporting",
    "KnowledgeCuratorAgent": "reporting",
    "SubmissionPackagerAgent": "reporting",
}


def build_stage(name: str, llm_runtime: LLMRuntime | None = None) -> WorkflowStage:
    """Instantiate a registered deterministic workflow stage.

    Inputs:
        name: Public stage name. Historical names still end with `Agent` to keep
            artifact logs and CLI calls stable during the SDK-alignment migration.
        llm_runtime: Optional LLM runtime for stages that call SDK Agents.
    Outputs:
        A WorkflowStage instance ready for execute().
    """

    try:
        cls = STAGE_REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(STAGE_REGISTRY))
        raise ValueError(f"unknown workflow stage {name}; known stages: {known}") from exc
    return cls(llm_runtime=llm_runtime)


build_agent = build_stage
AGENT_REGISTRY = STAGE_REGISTRY
AGENT_DEPARTMENTS = STAGE_DEPARTMENTS


# End of file: registry for deterministic workflow stages used by CLI pipelines.
