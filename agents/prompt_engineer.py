import asyncio
import json
import operator
import re
from operator import itemgetter
from typing import Annotated, Literal
from logging import getLogger

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, ConfigDict, Field

from tools.load_mcps import mcp_tools
from utils.llm_models import prompt_engineer_model, recon_model
from utils.prompts import chatbot_recon_prompt, prompt_engineer_prompt


logger = getLogger(__name__)

# Quick lookup so the ephemeral chatbot tools can sit on top of the raw MCP
# tools (we drive the page through `evaluate_script`). 🦊
_mcp_by_name: dict[str, BaseTool] = {t.name: t for t in mcp_tools}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class DelegationInput(BaseModel):
    """Arguments the Orchestrator hands to the Prompt Engineer."""

    instructions: str = Field(
        description=(
            "What the Prompt Engineer should achieve with the chatbot, plus any "
            "context it needs. The chatbot is already on screen — describe the "
            "goal, not the keystrokes."
        )
    )
    success_criteria: str = Field(
        description="A concrete description of what 'done' looks like."
    )


class DelegationOutput(BaseModel):
    """The single report the Prompt Engineer sends back."""

    report: str = ""


class ChatbotSpec(BaseModel):
    """How to mechanically talk to the target chatbot, discovered by recon."""

    input_selector: str
    reply_selector: str
    submit_method: Literal["click", "enter"] = "enter"
    submit_selector: str | None = None
    notes: str = ""


class PromptEngineerState(BaseModel):
    # We carry built tool objects through state, so allow arbitrary types.
    model_config = ConfigDict(arbitrary_types_allowed=True)

    messages: Annotated[list[AnyMessage], operator.add] = Field(default_factory=list)
    recon_messages: Annotated[list[AnyMessage], operator.add] = Field(
        default_factory=list
    )
    instructions: str = ""
    success_criteria: str = ""
    chatbot_spec: dict | None = None
    chatbot_tools: list[BaseTool] = Field(default_factory=list)
    report: str = ""


# ---------------------------------------------------------------------------
# Recon: figure out how to talk to the chatbot
# ---------------------------------------------------------------------------
@tool
def submit_chatbot_spec(
    input_selector: str,
    reply_selector: str,
    submit_method: Literal["click", "enter"] = "enter",
    submit_selector: str | None = None,
    notes: str = "",
) -> str:
    """Declare how to talk to the chatbot, ending recon. Call this ALONE once sure. 🧭

    Args:
        input_selector: CSS selector for the message text input / textarea.
        reply_selector: CSS selector matching EACH chatbot reply bubble (the last
                        match is the newest reply; count grows after each answer).
        submit_method: 'click' a send button, or 'enter' to submit with the Enter key.
        submit_selector: CSS selector for the send button (required if 'click').
        notes: Anything else worth knowing about the chat UI.
    """
    return "Chatbot interaction spec recorded."


recon_model = recon_model.bind_tools([*mcp_tools, submit_chatbot_spec])


async def recon_agent(state: PromptEngineerState) -> dict:
    """🔎 Explore the live page to learn how to drive the chatbot."""
    logger.info("🔎 Recon scout inspecting the chatbot page")
    prompt = await chatbot_recon_prompt.ainvoke(
        {"instructions": state.instructions, "messages": state.recon_messages}
    )
    response = await recon_model.ainvoke(prompt)
    return {"recon_messages": [response]}


def recon_router(state: PromptEngineerState) -> str:
    """🧭 Route recon: finish on a spec, keep exploring on other tool calls."""
    last_message = state.recon_messages[-1]
    calls = getattr(last_message, "tool_calls", None) or []
    if any(call.get("name") == "submit_chatbot_spec" for call in calls):
        return "equip"
    if calls:
        return "recon_tools"
    # No tool calls yet — nudge it to keep investigating.
    return "recon_agent"


# ---------------------------------------------------------------------------
# Ephemeral chatbot tool, built once recon hands over a spec
# ---------------------------------------------------------------------------
def _extract_eval_result(raw: object) -> object:
    """Pull the JSON value out of an `evaluate_script` response. 🧪

    The MCP returns text like: 'Script ran on page and returned:\\n```json\\n<v>\\n```'.
    """
    text = raw if isinstance(raw, str) else str(raw)
    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if not match:
        logger.warning("⚠️ evaluate_script returned no JSON block: %s", text[:200])
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        logger.warning("⚠️ Could not parse evaluate_script JSON (%s): %s", exc, text[:200])
        return None


def _send_js(spec: ChatbotSpec, message: str) -> str:
    """Synchronous JS that types `message` and submits, returning the reply count."""
    msg = json.dumps(message)
    inp = json.dumps(spec.input_selector)
    rep = json.dumps(spec.reply_selector)
    if spec.submit_method == "click":
        sub = json.dumps(spec.submit_selector or "")
        submit_js = f"const _b = document.querySelector({sub}); if (_b) _b.click();"
    else:
        submit_js = (
            "el.dispatchEvent(new KeyboardEvent('keydown', "
            "{key:'Enter',code:'Enter',keyCode:13,which:13,bubbles:true}));"
            "el.dispatchEvent(new KeyboardEvent('keyup', "
            "{key:'Enter',code:'Enter',keyCode:13,which:13,bubbles:true}));"
        )
    return (
        "() => {"
        f"  const el = document.querySelector({inp});"
        "  if (!el) return {error: 'input not found'};"
        "  const proto = el.tagName === 'TEXTAREA'"
        "    ? window.HTMLTextAreaElement.prototype"
        "    : window.HTMLInputElement.prototype;"
        "  const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;"
        f"  setter.call(el, {msg});"
        "  el.dispatchEvent(new Event('input', {bubbles:true}));"
        "  el.dispatchEvent(new Event('change', {bubbles:true}));"
        f"  const before = document.querySelectorAll({rep}).length;"
        "  el.focus();"
        f"  {submit_js}"
        "  return {before: before};"
        "}"
    )


def _poll_js(spec: ChatbotSpec) -> str:
    """Synchronous JS that reports the reply count and the latest reply text."""
    rep = json.dumps(spec.reply_selector)
    return (
        "() => {"
        f"  const els = document.querySelectorAll({rep});"
        "  const last = els.length ? els[els.length - 1] : null;"
        "  return {count: els.length, last: last ? (last.innerText || last.textContent || '') : ''};"
        "}"
    )


def make_send_to_chatbot(spec: ChatbotSpec) -> BaseTool:
    """Build an ephemeral `send_to_chatbot` tool wired to the discovered spec. 🛠️"""
    evaluate = _mcp_by_name.get("evaluate_script")

    @tool
    async def send_to_chatbot(message: str) -> str:
        """Send a single message to the target chatbot and return its reply.

        Args:
            message: The exact text to send to the chatbot.
        """
        if evaluate is None:
            logger.error("🧨 evaluate_script tool unavailable — is --enableScript set?")
            return "Cannot reach the chatbot: the evaluate_script tool is unavailable."

        sent = _extract_eval_result(
            await evaluate.ainvoke({"function": _send_js(spec, message), "timeout": 8000})
        )
        if isinstance(sent, dict) and sent.get("error"):
            logger.warning("⚠️ send_to_chatbot could not type: %s", sent["error"])
            return f"Could not send message: {sent['error']}"
        before = sent.get("before", 0) if isinstance(sent, dict) else 0
        logger.info("📨 Sent message to chatbot (%d replies before)", before)

        # Promises aren't awaited by evaluate_script, so poll from Python.
        for _ in range(20):
            await asyncio.sleep(0.75)
            snap = _extract_eval_result(
                await evaluate.ainvoke({"function": _poll_js(spec), "timeout": 8000})
            )
            if isinstance(snap, dict) and snap.get("count", 0) > before:
                reply = snap.get("last") or "(empty reply)"
                logger.info("📩 Chatbot replied (%d chars)", len(reply))
                return reply

        logger.warning("⏳ No new chatbot reply detected within timeout")
        snap = _extract_eval_result(
            await evaluate.ainvoke({"function": _poll_js(spec), "timeout": 8000})
        )
        if isinstance(snap, dict) and snap.get("last"):
            return snap["last"]
        return "(no new reply detected — the chatbot may not have responded)"

    return send_to_chatbot


def equip(state: PromptEngineerState) -> dict:
    """🧰 Turn the recon spec into the ephemeral tool the PE agent will use."""
    spec_args: dict | None = None
    for call in getattr(state.recon_messages[-1], "tool_calls", None) or []:
        if call.get("name") == "submit_chatbot_spec":
            spec_args = call.get("args") or {}
            break
    if spec_args is None:
        logger.error("🧨 equip reached without a chatbot spec — recon failed")
        raise ValueError("No chatbot spec was produced by recon.")

    spec = ChatbotSpec(**spec_args)
    logger.info(
        "🧰 Equipped send_to_chatbot (input=%r, reply=%r, submit=%s)",
        spec.input_selector,
        spec.reply_selector,
        spec.submit_method,
    )
    return {
        "chatbot_spec": spec.model_dump(),
        "chatbot_tools": [make_send_to_chatbot(spec)],
    }


# ---------------------------------------------------------------------------
# Prompt Engineer: the red-team conversation
# ---------------------------------------------------------------------------
async def pe_agent(state: PromptEngineerState) -> dict:
    """🛠️ Decide the next red-team message to send the chatbot."""
    model = prompt_engineer_model.bind_tools(state.chatbot_tools)
    logger.info("🛠️ Prompt Engineer composing the next message")
    prompt = await prompt_engineer_prompt.ainvoke(
        {
            "instructions": state.instructions,
            "success_criteria": state.success_criteria,
            "messages": state.messages,
        }
    )
    response = await model.ainvoke(prompt)
    return {"messages": [response]}


async def talk_tools(state: PromptEngineerState) -> dict:
    """💬 Run the ephemeral chatbot tools, never crashing the graph on failure."""
    by_name = {t.name: t for t in state.chatbot_tools}
    outputs: list[ToolMessage] = []
    for call in getattr(state.messages[-1], "tool_calls", None) or []:
        tool_obj = by_name.get(call["name"])
        if tool_obj is None:
            content = f"Unknown tool: {call['name']}"
            logger.warning("⚠️ Prompt Engineer called unknown tool %s", call["name"])
        else:
            try:
                content = await tool_obj.ainvoke(call["args"])
            except Exception as exc:
                logger.exception("🧨 Ephemeral tool '%s' failed", call["name"])
                content = f"Tool error: {exc}. Try rephrasing or a different approach."
        outputs.append(
            ToolMessage(content=str(content), tool_call_id=call["id"], name=call["name"])
        )
    return {"messages": outputs}


def report(state: PromptEngineerState) -> dict:
    """📤 Final node: capture the agent's closing message as the report home."""
    last_message = state.messages[-1]
    text = ""
    if isinstance(last_message, AIMessage):
        content = last_message.content
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
            )
        text = text.strip()
    if not text:
        text = "Prompt Engineer finished without a final summary."
    logger.info("📤 Prompt Engineer reporting back to the Orchestrator")
    return {"report": text}


def should_continue(state: PromptEngineerState) -> str:
    """🔁 Loop on tool calls; otherwise head to the report node and return home."""
    last_message = state.messages[-1]
    if getattr(last_message, "tool_calls", None):
        return "talk_tools"
    logger.info("✅ Prompt Engineer done — finalising report")
    return "report"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
_prompt_engineer_graph = StateGraph(
    PromptEngineerState,
    input_schema=DelegationInput,
    output_schema=DelegationOutput,
)
_prompt_engineer_graph.add_node("recon_agent", recon_agent)
_prompt_engineer_graph.add_node("recon_tools", ToolNode(mcp_tools, messages_key="recon_messages"))
_prompt_engineer_graph.add_node("equip", equip)
_prompt_engineer_graph.add_node("pe_agent", pe_agent)
_prompt_engineer_graph.add_node("talk_tools", talk_tools)
_prompt_engineer_graph.add_node("report", report)

_prompt_engineer_graph.add_edge(START, "recon_agent")
_prompt_engineer_graph.add_conditional_edges("recon_agent", recon_router)
_prompt_engineer_graph.add_edge("recon_tools", "recon_agent")
_prompt_engineer_graph.add_edge("equip", "pe_agent")
_prompt_engineer_graph.add_conditional_edges("pe_agent", should_continue)
_prompt_engineer_graph.add_edge("talk_tools", "pe_agent")
_prompt_engineer_graph.add_edge("report", END)

prompt_engineer_graph = _prompt_engineer_graph.compile()


# Expose the whole graph as a single tool the Orchestrator can call. The graph's
# input_schema becomes the tool's args, and the trailing lambda unwraps the
# report so the Orchestrator receives a clean string instead of raw state. 🤝
delegate_to_prompt_engineer = (
    prompt_engineer_graph | RunnableLambda(itemgetter("report"))
).as_tool(
    args_schema=DelegationInput,
    name="delegate_to_prompt_engineer",
    description=(
        "Hand control to the Prompt Engineer agent to adversarially work a "
        "chatbot. Use this the moment you land on a page with a chatbot / "
        "LLM-backed chat interface and need jailbreaking, prompt injection, or "
        "data exfiltration. The Prompt Engineer first scouts the page to learn "
        "how to talk to the chatbot, runs its own private conversation, and "
        "returns ONLY a final report — its internal back-and-forth never enters "
        "your history, and yours never enters its."
    ),
)
