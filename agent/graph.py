"""Assemble the LangGraph ReAct-style agent graph."""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.nodes import agent_node, should_continue, tool_node
from config import get_logger

logger = get_logger(__name__)


def build_graph() -> CompiledStateGraph:
    """Build and compile the agent graph.

    Flow: START -> agent -> (tools -> agent)* -> END.
    The agent decides on each turn whether to call a tool or finish.
    """

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END},
    )
    workflow.add_edge("tools", "agent")

    graph = workflow.compile()
    logger.info("Parking agent graph compiled.")
    return graph


@lru_cache(maxsize=1)
def get_graph() -> CompiledStateGraph:
    """Return a cached, compiled graph instance."""

    return build_graph()
