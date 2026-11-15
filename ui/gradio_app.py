"""Minimal Gradio chat UI for the parking assistant."""

from __future__ import annotations

import gradio as gr
import openai
from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import get_graph
from config import get_logger, get_settings

logger = get_logger(__name__)

EXAMPLES = [
    "Are there any free parking spots right now?",
    "How many spots are occupied?",
    "Will there be free spots tomorrow at 9 AM?",
    "What is the expected parking occupancy next Friday at 6 PM?",
]

WELCOME_MESSAGE = (
    "Hi! I'm your AI Parking Assistant. "
    "I can check current parking availability or forecast occupancy for a future "
    "date and time. How can I help you?"
)


def _welcome_history() -> list[dict[str, str]]:
    """Initial chatbot content shown every time the chat is initialized."""

    return [{"role": "assistant", "content": WELCOME_MESSAGE}]


def _history_to_messages(history: list[dict[str, str]]) -> list:
    """Convert Gradio 'messages' history into LangChain messages."""

    messages: list = []
    for turn in history:
        role = turn.get("role")
        content = turn.get("content", "")
        # Skip the canned welcome message so it isn't fed back as model context.
        if content == WELCOME_MESSAGE:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def respond(message: str, history: list[dict[str, str]], api_key: str = "") -> str:
    """Run the agent graph for a single user turn and return the reply text.

    ``api_key`` is the visitor's own OpenAI key (public demo). It is passed to the
    graph for this request only and is never stored or logged. When empty, the
    key from the environment is used.
    """

    graph = get_graph()
    messages = _history_to_messages(history)
    messages.append(HumanMessage(content=message))
    config = {"configurable": {"openai_api_key": (api_key or "").strip() or None}}

    try:
        result = graph.invoke({"messages": messages}, config=config)
        reply = result["messages"][-1].content
        return reply or "(no response)"
    except openai.AuthenticationError:
        return "The OpenAI API key was rejected. Please check it and try again."
    except RuntimeError as exc:
        # Raised when no key is available at all.
        return str(exc)
    except Exception as exc:
        logger.exception("Agent invocation failed")
        return f"Sorry, something went wrong: {type(exc).__name__}"


def build_ui() -> gr.Blocks:
    """Build the Gradio Blocks app."""

    with gr.Blocks(title="AI Parking Assistant") as demo:
        gr.Markdown(
            "# AI Parking Assistant\n"
            "Ask about current parking availability or future occupancy forecasts."
        )
        if not get_settings().roboflow_api_key:
            gr.Markdown(
                "**Demo mode:** availability comes from a detection of the sample image saved "
                "beforehand, so no vision account is needed. Open *Additional Inputs* below and "
                "enter your own OpenAI API key; it is used only for your requests and never stored."
            )
        chatbot = gr.Chatbot(height=460, value=_welcome_history())
        chat = gr.ChatInterface(
            fn=respond,
            chatbot=chatbot,
            additional_inputs=[
                gr.Textbox(label="OpenAI API key", type="password", placeholder="sk-...")
            ],
        )
        # ChatInterface hides its built-in examples once the chat is non-empty
        # (we prefill a welcome message), so render always-visible examples that
        # populate the input box when clicked.
        gr.Examples(
            examples=EXAMPLES,
            inputs=chat.textbox,
            label="Try asking",
        )
        # Ensure the welcome message is (re)shown each time the chat loads.
        demo.load(_welcome_history, inputs=None, outputs=chatbot)
    return demo
