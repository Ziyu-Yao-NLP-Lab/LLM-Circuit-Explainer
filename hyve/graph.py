from langgraph.graph import StateGraph, END
from hyve.state import AgentState
from hyve.nodes import (
    node_obs_plan, node_obs_agentic,
    node_hyp_gen,
    node_val_plan, node_val_agentic,
    node_next_component, node_classify, node_role_describe, node_summarize,
    route_after_decision, route_after_next,
)


def build_graph(tool_executor, skip_validation: bool = False, taxonomy: bool = False):
    if tool_executor is None:
        raise ValueError("build_graph() requires a sandbox-bound tool_executor")

    finalize_name = "classify" if taxonomy else "role_describe"
    finalize_node = node_classify if taxonomy else node_role_describe

    def obs_agentic(state: AgentState) -> dict:
        return node_obs_agentic(state, tool_executor)

    def val_agentic(state: AgentState) -> dict:
        return node_val_agentic(state, tool_executor)

    g = StateGraph(AgentState)

    g.add_node("obs_plan", node_obs_plan)
    g.add_node("obs_agentic", obs_agentic)

    g.add_node("hyp_gen", node_hyp_gen)

    if not skip_validation:
        g.add_node("val_plan", node_val_plan)
        g.add_node("val_agentic", val_agentic)

    g.add_node("next_component", node_next_component)
    g.add_node(finalize_name, finalize_node)
    g.add_node("summarize", node_summarize)

    g.set_entry_point("obs_plan")

    g.add_edge("obs_plan", "obs_agentic")
    g.add_edge("obs_agentic", "hyp_gen")

    if skip_validation:
        g.add_edge("hyp_gen", "next_component")
    else:
        g.add_edge("hyp_gen", "val_plan")
        g.add_edge("val_plan", "val_agentic")

        g.add_conditional_edges(
            "val_agentic",
            route_after_decision,
            {
                "next_component": "next_component",
                "hyp_gen": "hyp_gen",
            },
        )

    g.add_conditional_edges(
        "next_component",
        route_after_next,
        {
            "obs_plan": "obs_plan",
            "finalize": finalize_name,
        },
    )

    g.add_edge(finalize_name, "summarize")
    g.add_edge("summarize", END)

    return g.compile()
