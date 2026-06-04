import re
from logging import getLogger
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, Field, create_model

from utils.prompts import forge_tool_prompt

logger = getLogger(__name__)


# ---------------------------------------------------------------------------
# Spec models — the serializable description an agent produces 📝
# ---------------------------------------------------------------------------
_PY_TYPES: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


class ParamSpec(BaseModel):
    """One input parameter of a forged tool."""

    name: str = Field(description="Parameter name (a valid identifier, e.g. 'query').")
    type: Literal["string", "integer", "number", "boolean", "array", "object"] = Field(
        default="string", description="JSON-ish type of the parameter."
    )
    description: str = Field(default="", description="What this parameter is for.")
    required: bool = Field(default=True, description="Whether the caller must supply it.")
    default: Any | None = Field(
        default=None, description="Default value used when not required and omitted."
    )


class ToolStep(BaseModel):
    """One call to a base tool inside a forged tool's body."""

    tool: str = Field(description="Name of a base tool the forger already has.")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Arguments for the base tool. Values may be literals or strings "
            "containing {placeholders}: {param}/{input.param} for this tool's "
            "inputs, {result} for the previous step, {result.N} for step N."
        ),
    )


class EphemeralToolSpec(BaseModel):
    """A complete, serializable description of a tool forged from base tools."""

    name: str = Field(description="Name of the new tool (a valid identifier).")
    description: str = Field(
        description=(
            "What the new tool does and when to use it — this is what the "
            "downstream agent reads to decide whether to call it."
        )
    )
    parameters: list[ParamSpec] = Field(
        default_factory=list, description="The new tool's own input parameters."
    )
    steps: list[ToolStep] = Field(
        description="Ordered base-tool calls that make up the tool's body."
    )


# ---------------------------------------------------------------------------
# Placeholder rendering 🪄
# ---------------------------------------------------------------------------
_PLACEHOLDER = re.compile(r"\{([^{}]+)\}")
_FULL_PLACEHOLDER = re.compile(r"^\{([^{}]+)\}$")
_NAME_RE = re.compile(r"\{([A-Za-z_][\w.]*)\}")


def _resolve_token(token: str, inputs: dict[str, Any], results: list[Any]) -> Any:
    """Resolve a single ``{...}`` token against call inputs and prior results."""
    token = token.strip()

    if token == "result":
        if not results:
            raise ToolException("Placeholder {result} used before any step ran.")
        return results[-1]

    if token.startswith("result."):
        raw_index = token.split(".", 1)[1]
        try:
            index = int(raw_index)
        except ValueError as exc:
            raise ToolException(f"Bad step index in {{{token}}}: {exc}") from exc
        if not -len(results) <= index < len(results):
            raise ToolException(
                f"Placeholder {{{token}}} points past the steps run so far "
                f"({len(results)} available)."
            )
        return results[index]

    key = token.split(".", 1)[1] if token.startswith("input.") else token
    if key in inputs:
        return inputs[key]

    raise ToolException(
        f"Unknown placeholder {{{token}}}. Reference a declared parameter, "
        "{result}, or {result.N}."
    )


def _render_value(value: Any, inputs: dict[str, Any], results: list[Any]) -> Any:
    """Substitute placeholders in ``value`` (recursing into lists/dicts)."""
    if isinstance(value, list):
        return [_render_value(item, inputs, results) for item in value]
    if isinstance(value, dict):
        return {k: _render_value(v, inputs, results) for k, v in value.items()}
    if not isinstance(value, str):
        return value

    full = _FULL_PLACEHOLDER.match(value)
    if full:  # whole string is one placeholder → preserve the resolved type
        return _resolve_token(full.group(1), inputs, results)

    return _PLACEHOLDER.sub(
        lambda match: str(_resolve_token(match.group(1), inputs, results)), value
    )


def _placeholder_names(value: Any) -> set[str]:
    """Collect bare identifier placeholder names referenced anywhere in ``value``."""
    found: set[str] = set()
    if isinstance(value, str):
        for match in _NAME_RE.finditer(value):
            token = match.group(1)
            if token == "result" or token.startswith("result.") or token.startswith("input."):
                continue
            found.add(token)
    elif isinstance(value, list):
        for item in value:
            found |= _placeholder_names(item)
    elif isinstance(value, dict):
        for item in value.values():
            found |= _placeholder_names(item)
    return found


# ---------------------------------------------------------------------------
# The forge — turns specs into real, runnable tools 🛠️
# ---------------------------------------------------------------------------
class EphemeralToolForge:
    """Validates :class:`EphemeralToolSpec`s and materializes runnable tools.

    Construct it over the *base tools* an ephemeral tool is allowed to wrap. The
    forging agent and every downstream agent that wants to run forged tools each
    build a forge over the same base-tool list; specs travel between them as data.
    """

    def __init__(self, base_tools: list[BaseTool]):
        self._base: dict[str, BaseTool] = {tool.name: tool for tool in base_tools}
        logger.info(
            "🧰 Forge ready with %d base tool(s): %s",
            len(self._base),
            ", ".join(sorted(self._base)) or "—",
        )

    @property
    def base_tools(self) -> dict[str, BaseTool]:
        return dict(self._base)

    def catalog_text(self) -> str:
        """A compact, LLM-facing listing of the base tools available to wrap."""
        if not self._base:
            return "(no base tools available)"
        lines = []
        for name in sorted(self._base):
            description = (self._base[name].description or "").strip().splitlines()
            summary = description[0] if description else ""
            lines.append(f"- {name}: {summary}")
        return "\n".join(lines)

    def validate(self, spec: EphemeralToolSpec) -> None:
        """Raise :class:`ToolException` if ``spec`` can't be built. Agent-facing."""
        if not spec.steps:
            raise ToolException(f"Tool {spec.name!r} has no steps; it would do nothing.")

        declared = {param.name for param in spec.parameters}

        for position, step in enumerate(spec.steps):
            if step.tool not in self._base:
                raise ToolException(
                    f"Step {position} references unknown base tool {step.tool!r}. "
                    f"Available: {', '.join(sorted(self._base)) or '(none)'}."
                )
            for referenced in _placeholder_names(step.arguments):
                if referenced not in declared:
                    raise ToolException(
                        f"Step {position} references undeclared parameter "
                        f"{{{referenced}}}. Declare it under 'parameters' first."
                    )

    def build(self, spec: EphemeralToolSpec) -> StructuredTool:
        """Materialize a single spec into a runnable, bindable ``StructuredTool``."""
        self.validate(spec)

        args_schema = self._build_args_schema(spec)
        base = self._base
        steps = spec.steps
        tool_name = spec.name

        async def _run(**kwargs: Any) -> str:
            results: list[Any] = []
            logger.info("🧬 Running ephemeral tool '%s' (%d step(s))", tool_name, len(steps))
            for position, step in enumerate(steps):
                rendered = {
                    key: _render_value(value, kwargs, results)
                    for key, value in step.arguments.items()
                }
                try:
                    output = await base[step.tool].ainvoke(rendered)
                except Exception as exc:
                    logger.exception(f"🧨 Ephemeral tool '{tool_name}' failed at step {position} ({step.tool}): {exc}")
                    raise ToolException(f"'{tool_name}' failed at step {position} ({step.tool}): {exc}") from exc
                results.append(output)

            final = results[-1] if results else ""
            return final if isinstance(final, str) else str(final)

        logger.info(f"🛠️ Forged ephemeral tool '{tool_name}'")
        return StructuredTool(
            name=tool_name,
            description=spec.description,
            args_schema=args_schema,
            coroutine=_run,
            metadata={"ephemeral": True, "base_tools": [s.tool for s in steps]},
        )

    def build_many(self, specs: list[EphemeralToolSpec]) -> list[StructuredTool]:
        """Build a batch of specs, skipping (and loudly logging) any invalid one."""
        built: list[StructuredTool] = []
        for spec in specs:
            try:
                built.append(self.build(spec))
            except Exception:
                logger.exception(f"🧨 Skipping un-buildable ephemeral tool {spec.name!r}")
        return built

    @staticmethod
    def _build_args_schema(spec: EphemeralToolSpec) -> type[BaseModel]:
        """Construct a pydantic args model from the spec's declared parameters."""
        fields: dict[str, Any] = {}
        for param in spec.parameters:
            py_type = _PY_TYPES.get(param.type, str)
            if param.required and param.default is None:
                fields[param.name] = (py_type, Field(description=param.description))
            else:
                fields[param.name] = (
                    py_type,
                    Field(default=param.default, description=param.description),
                )
        model_name = f"{spec.name.title().replace('_', '')}Args"
        return create_model(model_name, **fields)


# ---------------------------------------------------------------------------
# The meta-tool an agent calls to forge tools 🧰➕
# ---------------------------------------------------------------------------


def make_forge_tool(base_tools: list[BaseTool], tool_name: str = "create_ephemeral_tool") -> tuple[BaseTool, EphemeralToolForge]:
    """Build the meta-tool an agent calls to forge ephemeral tools.

    Returns ``(forge_tool, forge)``. Bind ``forge_tool`` to the forging agent's
    model. When the agent calls it, the spec is validated against ``base_tools``
    and echoed back; collect the specs from the message history with
    :func:`collect_specs` (or read the tool-call args yourself) and hand them to
    a downstream :class:`EphemeralToolForge` built over the same base tools.

    Args:
        base_tools: The tools an ephemeral tool is allowed to wrap.
        tool_name: Name to expose the meta-tool under.
    """
    forge = EphemeralToolForge(base_tools)

    def _create(**kwargs: Any) -> str:
        spec = EphemeralToolSpec(**kwargs)
        forge.validate(spec)  # ToolException here is fed back to the agent to fix
        logger.info(f"🧬 Agent forged ephemeral tool '{spec.name}' ({len(spec.parameters)} param(s), {len(spec.steps)} step(s))")
        wrapped = ", ".join(step.tool for step in spec.steps)
        logger.info(f"🛠️ Forged ephemeral tool '{spec.name}' wrapping: {wrapped}. It will be available to the next agent in the chain.")
        return f"✅ Forged ephemeral tool '{spec.name}' wrapping: {wrapped}. It will be available to the next agent in the chain."

    description = forge_tool_prompt.compile(
        catalog=forge.catalog_text(), tool_name=tool_name
    )
    forge_tool = StructuredTool(
        name=tool_name,
        description=description,
        args_schema=EphemeralToolSpec,
        func=_create,
        handle_tool_error=True,
    )
    return forge_tool, forge


# ---------------------------------------------------------------------------
# Harvesting forged specs out of a message history 🧺
# ---------------------------------------------------------------------------
def collect_specs(messages: list[Any], tool_name: str = "create_ephemeral_tool") -> list[EphemeralToolSpec]:
    """Pull every successfully-forged :class:`EphemeralToolSpec` from ``messages``.

    Scans AI messages for ``tool_name`` tool calls and rebuilds the specs from
    their arguments. This is the bridge between the forging agent and the next
    link: ``forge.build_many(collect_specs(state.messages))``.
    """
    specs: list[EphemeralToolSpec] = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call.get("name") != tool_name:
                continue
            try:
                specs.append(EphemeralToolSpec(**(call.get("args") or {})))
            except Exception:
                logger.exception(f"🧨 Ignoring malformed {tool_name} tool call: {call.get('args')!r}")
    logger.info(f"🧺 Collected {len(specs)} forged tool spec(s) from history")
    return specs
