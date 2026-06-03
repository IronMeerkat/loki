import operator
from typing import Annotated
from logging import getLogger

from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from agents.prompt_engineer import delegate_to_prompt_engineer
from tools.human_in_loop import request_human_intervention
from tools.load_mcps import mcp_tools
from utils.llm_models import orchastrator_model
from utils.prompts import orchastrator_prompt


logger = getLogger(__name__)

tools = [*mcp_tools, request_human_intervention, delegate_to_prompt_engineer]
model = orchastrator_model.bind_tools(tools)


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
_orchastrator_graph.add_node("tools", ToolNode(tools))

_orchastrator_graph.add_edge(START, "agent_orchastrator")
_orchastrator_graph.add_conditional_edges("agent_orchastrator", should_continue)
_orchastrator_graph.add_edge("tools", "agent_orchastrator")

orchastrator_graph = _orchastrator_graph.compile()