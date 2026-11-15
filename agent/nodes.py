"""Graph nodes and routing logic for the ReAct-style parking agent."""

from __future__ import annotations

from langchain_core.messages import SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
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


def _build_llm(api_key: str | None = None) -> Runnable:
    """Build the chat model. A per-request key (public demo) wins over the environment."""

    settings = get_settings()
    key = api_key or settings.openai_api_key
    if not key:
        raise RuntimeError(
            "An OpenAI API key is required: enter it in the app, or set OPENAI_API_KEY in your .env file."
        )
    llm = ChatOpenAI(model=settings.openai_model, temperature=0, api_key=key)
    return llm.bind_tools(TOOLS)


def agent_node(state: MessagesState, config: RunnableConfig) -> dict:
    """LLM reasoning node: may answer directly or request tool calls."""

    api_key = (config.get("configurable") or {}).get("openai_api_key")
    messages = [SystemMessage(content=build_system_prompt()), *state["messages"]]
    response = _build_llm(api_key).invoke(messages)
    return {"messages": [response]}


def should_continue(state: MessagesState) -> str:
    """Route to the tools node if the last message contains tool calls."""

    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "end"
