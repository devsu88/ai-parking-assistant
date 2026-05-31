"""Graph nodes and routing logic for the ReAct-style parking agent."""

from __future__ import annotations

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from agent.prompts import build_system_prompt
from config import get_logger, get_settings
from tools import parking_availability_tool, parking_forecast_tool

logger = get_logger(__name__)

TOOLS = [parking_availability_tool, parking_forecast_tool]

# Tool node executes any tool calls requested by the model.
tool_node = ToolNode(TOOLS)


def _build_llm() -> ChatOpenAI:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Provide it in your .env file."
        )
    llm = ChatOpenAI(
        model=settings.openai_model,
        temperature=0,
        api_key=settings.openai_api_key,
    )
    return llm.bind_tools(TOOLS)


# Built once and reused; the system prompt datetime is refreshed per call.
_llm_with_tools = None


def agent_node(state: MessagesState) -> dict:
    """LLM reasoning node: may answer directly or request tool calls."""

    global _llm_with_tools
    if _llm_with_tools is None:
        _llm_with_tools = _build_llm()

    messages = [SystemMessage(content=build_system_prompt()), *state["messages"]]
    response = _llm_with_tools.invoke(messages)
    return {"messages": [response]}


def should_continue(state: MessagesState) -> str:
    """Route to the tools node if the last message contains tool calls."""

    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "end"
