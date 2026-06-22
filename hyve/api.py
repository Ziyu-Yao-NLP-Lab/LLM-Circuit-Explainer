"""Programmatic entry point for explaining a circuit.

This is the bring-your-own-model surface: resolve a provider (built-in via
get_provider, or your own object exposing .spec / .prompt_meta / .sandbox_tools /
.sandbox_codes_dir / .load_model_bundle()), then call explain_circuit().
"""
from dataclasses import asdict

from hyve.graph import build_graph
from hyve.sandbox import Sandbox
from hyve.state import AgentState
from hyve.tools import make_tool_executor


def select_components(spec, only):
    """Return (components, all_component_ids), optionally restricted to `only`.

    `only` is a list of component ids; order is preserved as given. Raises if any
    requested id is not in the spec.
    """
    if not only:
        return spec.components, spec.all_components
    by_id = {c["id"]: c for c in spec.components}
    missing = [cid for cid in only if cid not in by_id]
    if missing:
        raise ValueError(
            f"--only names unknown component(s) {missing}; available: {spec.all_components}"
        )
    components = [by_id[cid] for cid in only]
    return components, [c["id"] for c in components]


def build_initial_state(
    provider,
    *,
    max_iter: int = 3,
    max_execute_rounds: int = 5,
    hide_task_description: bool = False,
    skip_validation: bool = False,
    taxonomy: bool = False,
    output_dir: str | None = None,
    only: list | None = None,
) -> AgentState:
    spec = provider.spec
    components, all_components = select_components(spec, only)
    return {
        "task_id": spec.task_id,
        "task_description": spec.task_description,
        "task_examples": spec.examples,
        "components": components,
        "all_components": all_components,
        "model_name": spec.model_ref,
        "prompt_meta": asdict(provider.prompt_meta),

        "component_idx": 0,
        "current_component": all_components[0],

        "observation_plan": None,
        "obs_tool_trace": None,
        "val_tool_trace": None,
        "observation_code": None,
        "observation_result": None,
        "observation_nl": None,

        "current_hypothesis": None,
        "refuted_hypotheses": [],
        "hypothesis_iteration": 0,

        "validation_plan": None,
        "validation_code": None,
        "validation_result": None,
        "validation_decision": None,
        "validation_explanation": None,

        "validated_hypotheses": {},
        "component_artifacts": [],
        "component_classifications": None,
        "component_role_descriptions": None,
        "circuit_summary": None,

        "max_hypothesis_iterations": max_iter,
        "max_execute_rounds": max_execute_rounds,
        "hide_task_description": hide_task_description,
        "skip_validation": skip_validation,
        "taxonomy": taxonomy,
        "output_dir": output_dir,
        "error": None,
    }


def explain_circuit(
    provider,
    *,
    max_iter: int = 3,
    max_execute_rounds: int = 5,
    hide_task_description: bool = False,
    skip_validation: bool = False,
    taxonomy: bool = False,
    output_dir: str | None = None,
    only: list | None = None,
) -> dict:
    """Run observe -> hypothesize -> validate -> finalize -> summarize on a
    resolved provider and return the final agent state.

    `only` restricts the run to the named component ids (one or several)."""
    bundle = provider.load_model_bundle()
    components, _ = select_components(provider.spec, only)
    sandbox = Sandbox(
        bundle, components, provider.spec.examples, provider.sandbox_tools
    )
    tool_executor = make_tool_executor(sandbox, provider.sandbox_codes_dir)

    state = build_initial_state(
        provider,
        max_iter=max_iter,
        max_execute_rounds=max_execute_rounds,
        hide_task_description=hide_task_description,
        skip_validation=skip_validation,
        taxonomy=taxonomy,
        output_dir=output_dir,
        only=only,
    )
    graph = build_graph(tool_executor, skip_validation=skip_validation, taxonomy=taxonomy)
    return graph.invoke(state)
