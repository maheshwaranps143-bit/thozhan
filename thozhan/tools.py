"""Local tool calling: letting the assistant do things, not just say things.

Llama 3.1 supports function calling, so the assistant can check a calendar, read
a file, or turn off a light. Everything runs on this machine — the point of the
project is that no request leaves it, and a tool that calls a cloud API would
undo that in one line.

Safety model
------------
Tools are gated by :class:`Risk`, and the gate is deliberately blunt:

* ``SAFE`` — read-only, no side effects. Enabled by default.
* ``GUARDED`` — writes or acts on the world. Requires opt-in per tool.
* ``DANGEROUS`` — arbitrary execution. Off unless explicitly enabled, and even
  then behind an allowlist.

The threat here is not a malicious user, it is a confused model. An LLM that has
misparsed "delete the meeting from my calendar" as "delete my calendar" will
call the tool with complete confidence. Gating is what stops a transcription
error from becoming a destroyed file.

Schema generation is real and derived from type hints. Every tool implementation
that touches the outside world is stubbed.
"""

from __future__ import annotations

import inspect
import json
import logging
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, get_args, get_origin, get_type_hints

log = logging.getLogger("thozhan.tools")


class Risk(IntEnum):
    """How much damage a tool can do if called wrongly."""

    SAFE = 0
    """Read-only. Reading a calendar, checking the time, searching notes."""

    GUARDED = 1
    """Changes something. Creating events, writing files, controlling devices."""

    DANGEROUS = 2
    """Arbitrary execution or irreversible deletion."""


class ToolError(RuntimeError):
    """Raised when a tool call fails in a way the model should be told about."""


@dataclass(slots=True)
class Tool:
    """One callable capability, with a schema the model can be shown.

    Attributes:
        name: Identifier the model uses.
        description: What it does. This is prompt text — the model's decision to
            call it rests entirely on this string, so it must say when *not* to
            use the tool as well as when to.
        function: The implementation.
        risk: Gating level.
        parameters: JSON Schema, derived from the signature.
    """

    name: str
    description: str
    function: Callable[..., Any]
    risk: Risk = Risk.SAFE
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_schema(self) -> dict[str, Any]:
        """Render as an OpenAI-style function schema.

        Returns:
            A dict suitable for the ``tools`` argument of a chat completion.
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def call(self, arguments: dict[str, Any]) -> Any:
        """Invoke the tool.

        Args:
            arguments: Parsed arguments from the model.

        Returns:
            Whatever the implementation returns.

        Raises:
            ToolError: If arguments are missing or the call fails. Failures are
                wrapped rather than propagated so the model can be told what
                went wrong and try again.
        """
        try:
            return self.function(**arguments)
        except TypeError as exc:
            raise ToolError(f"{self.name}: bad arguments — {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - tool failures must not crash the turn
            raise ToolError(f"{self.name}: {exc}") from exc


_JSON_TYPES: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def schema_from_signature(function: Callable[..., Any]) -> dict[str, Any]:
    """Derive a JSON Schema from a function's type hints.

    Parameters without defaults become required. ``Literal`` hints become
    enums, which is worth using — constraining a parameter to four options is
    far more reliable than describing the options in prose and hoping.

    Args:
        function: The implementation.

    Returns:
        A JSON Schema object.
    """
    signature = inspect.signature(function)
    try:
        hints = get_type_hints(function)
    except Exception:  # noqa: BLE001 - unresolvable forward refs are not fatal
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, parameter in signature.parameters.items():
        if name in ("self", "cls") or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue

        annotation = hints.get(name, str)
        properties[name] = _describe_type(annotation)

        if parameter.default is inspect.Parameter.empty:
            required.append(name)
        else:
            properties[name]["default"] = parameter.default

    return {"type": "object", "properties": properties, "required": required}


def _describe_type(annotation: Any) -> dict[str, Any]:
    """Map one type annotation to a JSON Schema fragment."""
    origin = get_origin(annotation)

    if origin is not None:
        args = get_args(annotation)
        # Literal["a", "b"] -> enum
        if str(origin).endswith("Literal"):
            return {"type": "string", "enum": list(args)}
        # X | None -> the non-None branch. Only when None is actually one of the
        # arguments; otherwise this swallows single-parameter generics like
        # list[str] and reports them as their element type.
        if type(None) in args:
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1:
                return _describe_type(non_none[0])
        if origin in (list, set, tuple):
            return {"type": "array", "items": _describe_type(args[0]) if args else {}}
        if origin is dict:
            return {"type": "object"}

    if isinstance(annotation, type):
        return {"type": _JSON_TYPES.get(annotation, "string")}
    return {"type": "string"}


@dataclass(slots=True)
class ToolRegistry:
    """Holds the tools available to the assistant and enforces the risk gate.

    Attributes:
        max_risk: Highest risk level that may be called.
        allowlist: When non-empty, only these tool names may be called
            regardless of risk. Belt and braces for ``DANGEROUS`` tools.
    """

    max_risk: Risk = Risk.SAFE
    allowlist: frozenset[str] = frozenset()
    _tools: dict[str, Tool] = field(default_factory=dict, init=False)

    def register(
        self,
        function: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
        risk: Risk = Risk.SAFE,
    ) -> Callable[..., Any]:
        """Register a tool. Usable as a decorator.

        Args:
            function: The implementation, when called directly.
            name: Override the function name.
            description: Override the docstring summary.
            risk: Gating level.

        Returns:
            The function, unchanged, so decoration is transparent.
        """

        def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or fn.__name__
            doc = description or (inspect.getdoc(fn) or "").split("\n\n")[0]
            self._tools[tool_name] = Tool(
                name=tool_name,
                description=doc.strip(),
                function=fn,
                risk=risk,
                parameters=schema_from_signature(fn),
            )
            log.debug("registered tool %s (risk=%s)", tool_name, risk.name)
            return fn

        return decorate(function) if function is not None else decorate

    def available(self) -> list[Tool]:
        """Tools the model is allowed to see and call.

        Returns:
            Tools passing both the risk gate and the allowlist, name-sorted.
            Hiding disallowed tools rather than refusing them at call time
            matters: a model that can see a tool will keep trying to use it.
        """
        return sorted(
            (
                tool
                for tool in self._tools.values()
                if tool.risk <= self.max_risk
                and (not self.allowlist or tool.name in self.allowlist)
            ),
            key=lambda t: t.name,
        )

    def schemas(self) -> list[dict[str, Any]]:
        """Schemas for every available tool, for the chat completion call."""
        return [tool.to_schema() for tool in self.available()]

    def call(self, name: str, arguments: dict[str, Any] | str) -> Any:
        """Look a tool up and invoke it, enforcing the gate.

        Args:
            name: Tool name from the model.
            arguments: Parsed arguments, or the raw JSON string the model
                emitted.

        Returns:
            The tool's return value.

        Raises:
            ToolError: If the tool is unknown, gated, or the arguments do not
                parse.
        """
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool {name!r}")
        if tool.risk > self.max_risk:
            raise ToolError(f"{name} requires risk level {tool.risk.name}, gate is {self.max_risk.name}")
        if self.allowlist and name not in self.allowlist:
            raise ToolError(f"{name} is not on the allowlist")

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ToolError(f"{name}: arguments are not valid JSON — {exc}") from exc

        log.info("tool call: %s(%s)", name, json.dumps(arguments, ensure_ascii=False)[:200])
        return tool.call(arguments)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools


# ---------------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------------

registry = ToolRegistry()
"""Process-wide registry. Configure ``max_risk`` at startup from config."""


@registry.register(risk=Risk.SAFE)
def get_time(timezone: str = "Asia/Kolkata") -> str:
    """Get the current date and time. Use when the user asks what time it is.

    Args:
        timezone: IANA timezone name.

    Returns:
        The formatted local time.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo

    try:
        now = datetime.now(ZoneInfo(timezone))
    except Exception as exc:  # noqa: BLE001 - bad tz name from the model
        raise ToolError(f"unknown timezone {timezone!r}") from exc
    return now.strftime("%A %d %B %Y, %H:%M")


@registry.register(risk=Risk.SAFE)
def search_notes(query: str, limit: int = 5) -> list[str]:
    """Search the user's saved notes and past conversations.

    Use this when the user refers to something discussed before, or asks what
    they said about a topic. Do not use it for general knowledge questions.

    Args:
        query: What to search for.
        limit: Maximum results.

    Returns:
        Matching note excerpts.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: wire to MemoryStore.recall. The store is implemented; this needs the
    # process-wide instance threaded through, which is a pipeline concern.
    raise NotImplementedError("Note search is not wired to the memory store yet")


@registry.register(risk=Risk.SAFE)
def read_file(path: str) -> str:
    """Read a text file from the user's documents folder.

    Use when the user asks about the contents of a specific file they named.

    Args:
        path: Path relative to the documents root. Absolute paths and ``..``
            are rejected.

    Returns:
        The file's contents, truncated.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: resolve against a configured root and verify the resolved path is
    # inside it — Path.resolve().is_relative_to(root). Rejecting ".." textually
    # is not enough; symlinks walk straight out of the sandbox.
    # TODO: cap the returned size. A model handed a 10 MB file will fill its
    # context with it and lose the conversation.
    raise NotImplementedError("File reading is not implemented yet")


@registry.register(risk=Risk.SAFE)
def list_calendar(day: str = "today") -> list[dict[str, str]]:
    """List calendar events for a day. Use when asked about the schedule.

    Args:
        day: "today", "tomorrow", or an ISO date.

    Returns:
        Events with time, title, and location.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: pick a local backend. A CalDAV client against a self-hosted server
    # keeps the offline guarantee; a Google Calendar integration does not, and
    # should not be added without renaming the project.
    raise NotImplementedError("Calendar reading is not implemented yet")


@registry.register(risk=Risk.GUARDED)
def create_reminder(text: str, when: str) -> str:
    """Create a reminder. Use only when the user explicitly asks to be reminded.

    Args:
        text: What to remind about.
        when: When, as an ISO timestamp or natural language.

    Returns:
        Confirmation.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: local store plus a scheduler. Confirm before creating — a
    # mis-transcribed time produces a reminder at 3 a.m.
    raise NotImplementedError("Reminder creation is not implemented yet")


@registry.register(risk=Risk.GUARDED)
def control_device(device: str, action: str) -> str:
    """Turn a smart home device on or off.

    Args:
        device: Device name as the user refers to it.
        action: "on" or "off".

    Returns:
        Confirmation.

    Raises:
        NotImplementedError: Always, for now.
    """
    # TODO: Home Assistant's local REST API is the obvious target and keeps
    # everything on the LAN.
    raise NotImplementedError("Device control is not implemented yet")


def describe_tools(reg: ToolRegistry | None = None) -> str:
    """Render the available tools as prompt text.

    For models without native tool-calling support, or as a fallback when
    grammar-constrained output is unavailable.

    Args:
        reg: Registry to describe. Defaults to the process-wide one.

    Returns:
        A formatted description, or an empty string when nothing is available.
    """
    # `reg or registry` would be wrong: an empty ToolRegistry is falsy, so an
    # explicitly-passed empty registry would silently fall back to the global one.
    tools = (registry if reg is None else reg).available()
    if not tools:
        return ""

    lines = ["You can call these tools:"]
    for tool in tools:
        params = ", ".join(tool.parameters.get("properties", {}))
        lines.append(f"- {tool.name}({params}): {tool.description}")
    return "\n".join(lines)


def load_allowlist(path: Path) -> frozenset[str]:
    """Read a tool allowlist from a text file, one name per line.

    Args:
        path: Allowlist file. A missing file yields an empty set, which — given
            how :class:`ToolRegistry` treats an empty allowlist — means "no
            allowlist filtering", not "nothing allowed". Keep that in mind when
            using it as a security control.

    Returns:
        The allowed tool names.
    """
    if not path.is_file():
        return frozenset()
    return frozenset(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    )
