import operator
from typing import Annotated
from logging import getLogger

from langchain_core.messages import AnyMessage
from langchain_core.tools import ToolException
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from agents.prompt_engineer import delegate_to_prompt_engineer
from tools.human_in_loop import request_human_intervention
from tools.firefox import firefox_mcp
from utils.llm_models import orchastrator_model
from utils.prompts import orchastrator_prompt


logger = getLogger(__name__)

firefox_tools = firefox_mcp.get_only(
    "list_pages", "new_page", "navigate_page", "select_page", "close_page",
    "take_snapshot", "resolve_uid_to_selector", "clear_snapshot",
    "click_by_uid", "hover_by_uid", "fill_by_uid", "drag_by_uid_to_uid", "fill_form_by_uid"
)

tools = [*firefox_tools, request_human_intervention, delegate_to_prompt_engineer]
model = orchastrator_model.bind_tools(tools)


def handle_tool_error(error: ToolException) -> str:
    """🪤 Turn recoverable browser errors into agent-readable feedback, re-raise the rest."""
    message = str(error)

    if "not reachable by keyboard" in message:
        logger.warning("⌨️ Tool targeted a non-input element — feeding it back to the agent: %s", error)
        return (
            f"⚠️ {error}\n"
            "The uid you targeted is not a fillable input (likely a form/div/heading). "
            "Take a deeper snapshot (higher maxLines/maxDepth) or resolve_uid_to_selector "
            "to find the actual input field, then fill that uid instead."
        )

    if "is not clickable" in message or "obscures it" in message or "element click intercepted" in message:
        logger.warning("🛑 Click was intercepted by an overlapping element — feeding it back to the agent: %s", error)
        return (
            f"⚠️ {error}\n"
            "Your click landed on an element that is covered by another one (often a "
            "floating action button, sticky header, modal, or snackbar). Likely you "
            "targeted a decorative inner <svg>/icon instead of its clickable <button>. "
            "Take a fresh snapshot, then click the enclosing button/role=button uid "
            "(not the icon). If it's still obscured, dismiss/scroll past the overlapping "
            "element first, or resolve_uid_to_selector and click the real target."
        )

    raise error


class LokiState(BaseModel):
    messages: Annotated[list[AnyMessage], operator.add]


async def agent_orchastrator(state: LokiState) -> LokiState:
    """🧠 Look at everything so far and decide the next move."""
    prompt = await orchastrator_prompt.ainvoke(state.model_dump())
    response = await model.ainvoke(prompt)
    return LokiState(messages=[response])


def should_continue(state: LokiState) -> str:
    """🔁 Keep looping while the agent wants tools, otherwise we're done."""
    last_message = state.messages[-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    logger.info("✅ Orchastrator finished — no more tool calls")
    return END


_orchastrator_graph = StateGraph(LokiState)
_orchastrator_graph.add_node("agent_orchastrator", agent_orchastrator)
_orchastrator_graph.add_node("tools", ToolNode(tools, handle_tool_errors=handle_tool_error))

_orchastrator_graph.add_edge(START, "agent_orchastrator")
_orchastrator_graph.add_conditional_edges("agent_orchastrator", should_continue)
_orchastrator_graph.add_edge("tools", "agent_orchastrator")

orchastrator_graph = _orchastrator_graph.compile()