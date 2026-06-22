from typing import TypedDict, Optional


class AgentState(TypedDict):
    task_id: str
    task_description: str
    task_examples: list[dict]
    components: list[dict]
    all_components: list[str]
    model_name: str
    prompt_meta: dict

    component_idx: int
    current_component: str

    observation_plan: Optional[dict]
    obs_tool_trace: Optional[list]
    val_tool_trace: Optional[list]
    observation_code: Optional[str]
    observation_result: Optional[str]
    observation_nl: Optional[str]

    current_hypothesis: Optional[str]
    refuted_hypotheses: list[str]
    hypothesis_iteration: int

    validation_plan: Optional[dict]
    validation_code: Optional[str]
    validation_result: Optional[str]
    validation_decision: Optional[str]
    validation_explanation: Optional[str]

    validated_hypotheses: dict
    component_artifacts: list[dict]
    component_classifications: Optional[dict]
    component_role_descriptions: Optional[dict]
    circuit_summary: Optional[dict]

    max_hypothesis_iterations: int
    max_execute_rounds: int
    hide_task_description: bool
    skip_validation: bool
    taxonomy: bool
    output_dir: Optional[str]
    error: Optional[str]
