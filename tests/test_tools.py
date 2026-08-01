"""Tool calling: schema generation and the risk gate.

The gate tests matter more than the schema ones. The threat is not a malicious
user, it is a confused model calling a destructive tool with total confidence
after mis-hearing an instruction.
"""

from __future__ import annotations

from typing import Literal

import pytest

from thozhan.tools import (
    Risk,
    Tool,
    ToolError,
    ToolRegistry,
    describe_tools,
    get_time,
    load_allowlist,
    schema_from_signature,
)


class TestSchemaGeneration:
    def test_required_and_optional_parameters(self) -> None:
        def sample(required: str, optional: int = 5) -> str:
            return f"{required}{optional}"

        schema = schema_from_signature(sample)
        assert schema["required"] == ["required"]
        assert schema["properties"]["optional"]["default"] == 5

    def test_type_mapping(self) -> None:
        def sample(text: str, count: int, ratio: float, flag: bool) -> None: ...

        properties = schema_from_signature(sample)["properties"]
        assert properties["text"]["type"] == "string"
        assert properties["count"]["type"] == "integer"
        assert properties["ratio"]["type"] == "number"
        assert properties["flag"]["type"] == "boolean"

    def test_literal_becomes_an_enum(self) -> None:
        # Constraining to four options is far more reliable than describing them
        # in prose and hoping.
        def sample(action: Literal["on", "off"]) -> None: ...

        assert schema_from_signature(sample)["properties"]["action"]["enum"] == ["on", "off"]

    def test_optional_unwraps_to_the_inner_type(self) -> None:
        def sample(name: str | None = None) -> None: ...

        assert schema_from_signature(sample)["properties"]["name"]["type"] == "string"

    def test_list_becomes_an_array(self) -> None:
        def sample(items: list[str]) -> None: ...

        assert schema_from_signature(sample)["properties"]["items"]["type"] == "array"

    def test_varargs_are_skipped(self) -> None:
        def sample(a: str, *args: str, **kwargs: str) -> None: ...

        assert list(schema_from_signature(sample)["properties"]) == ["a"]


class TestTool:
    def test_call_forwards_arguments(self) -> None:
        tool = Tool(name="add", description="", function=lambda a, b: a + b)
        assert tool.call({"a": 1, "b": 2}) == 3

    def test_bad_arguments_become_tool_errors(self) -> None:
        tool = Tool(name="add", description="", function=lambda a, b: a + b)
        with pytest.raises(ToolError, match="bad arguments"):
            tool.call({"a": 1})

    def test_implementation_failures_are_wrapped(self) -> None:
        # A tool that raises must not crash the turn — the model needs to be
        # told what went wrong so it can try something else.
        def boom() -> None:
            raise ValueError("nope")

        with pytest.raises(ToolError, match="nope"):
            Tool(name="boom", description="", function=boom).call({})

    def test_openai_schema_shape(self) -> None:
        tool = Tool(name="x", description="does x", function=lambda: None)
        schema = tool.to_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "x"


class TestRegistry:
    def test_register_as_a_decorator(self) -> None:
        registry = ToolRegistry()

        @registry.register(risk=Risk.SAFE)
        def sample(query: str) -> str:
            """Do a thing."""
            return query

        assert "sample" in registry
        assert registry.available()[0].description == "Do a thing."

    def test_docstring_summary_becomes_the_description(self) -> None:
        registry = ToolRegistry()

        @registry.register
        def sample() -> None:
            """First line.

            Longer explanation that should not appear.
            """

        assert registry.available()[0].description == "First line."

    def test_gate_hides_riskier_tools(self) -> None:
        # Hiding rather than refusing at call time: a model that can see a tool
        # keeps trying to use it.
        registry = ToolRegistry(max_risk=Risk.SAFE)
        registry.register(lambda: None, name="safe", risk=Risk.SAFE)
        registry.register(lambda: None, name="guarded", risk=Risk.GUARDED)
        assert [t.name for t in registry.available()] == ["safe"]

    def test_raising_the_gate_reveals_tools(self) -> None:
        registry = ToolRegistry(max_risk=Risk.GUARDED)
        registry.register(lambda: None, name="guarded", risk=Risk.GUARDED)
        assert len(registry.available()) == 1

    def test_gated_call_is_refused(self) -> None:
        registry = ToolRegistry(max_risk=Risk.SAFE)
        registry.register(lambda: "done", name="dangerous", risk=Risk.DANGEROUS)
        with pytest.raises(ToolError, match="risk level"):
            registry.call("dangerous", {})

    def test_unknown_tool_is_refused(self) -> None:
        with pytest.raises(ToolError, match="unknown tool"):
            ToolRegistry().call("nope", {})

    def test_allowlist_restricts_further(self) -> None:
        registry = ToolRegistry(max_risk=Risk.DANGEROUS, allowlist=frozenset({"allowed"}))
        registry.register(lambda: None, name="allowed")
        registry.register(lambda: None, name="blocked")
        assert [t.name for t in registry.available()] == ["allowed"]
        with pytest.raises(ToolError, match="allowlist"):
            registry.call("blocked", {})

    def test_json_string_arguments_are_parsed(self) -> None:
        registry = ToolRegistry()
        registry.register(lambda a, b: a + b, name="add")
        assert registry.call("add", '{"a": 1, "b": 2}') == 3

    def test_malformed_json_arguments(self) -> None:
        registry = ToolRegistry()
        registry.register(lambda a: a, name="echo")
        with pytest.raises(ToolError, match="valid JSON"):
            registry.call("echo", "{not json")

    def test_available_is_name_sorted(self) -> None:
        registry = ToolRegistry()
        for name in ("zeta", "alpha", "mid"):
            registry.register(lambda: None, name=name)
        assert [t.name for t in registry.available()] == ["alpha", "mid", "zeta"]

    def test_schemas_match_available(self) -> None:
        registry = ToolRegistry(max_risk=Risk.SAFE)
        registry.register(lambda: None, name="safe")
        registry.register(lambda: None, name="guarded", risk=Risk.GUARDED)
        assert len(registry.schemas()) == 1


class TestBuiltIns:
    def test_get_time_returns_a_formatted_string(self) -> None:
        result = get_time("UTC")
        assert isinstance(result, str) and len(result) > 10

    def test_get_time_rejects_a_bad_timezone(self) -> None:
        with pytest.raises(ToolError, match="unknown timezone"):
            get_time("Mars/Olympus")

    def test_unimplemented_tools_raise_rather_than_fake(self) -> None:
        from thozhan.tools import list_calendar, read_file, search_notes

        for tool in (search_notes, read_file, list_calendar):
            with pytest.raises(NotImplementedError):
                tool("query")  # type: ignore[operator]


class TestDescribeTools:
    def test_renders_available_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(lambda query: None, name="search", description="Search things.")
        text = describe_tools(registry)
        assert "search(query)" in text

    def test_empty_registry_renders_nothing(self) -> None:
        assert describe_tools(ToolRegistry()) == ""


class TestAllowlist:
    def test_reads_names_and_skips_comments(self, tmp_path) -> None:
        path = tmp_path / "allow.txt"
        path.write_text("# comment\nget_time\n\nsearch_notes\n", encoding="utf-8")
        assert load_allowlist(path) == frozenset({"get_time", "search_notes"})

    def test_missing_file_is_empty(self, tmp_path) -> None:
        assert load_allowlist(tmp_path / "nope.txt") == frozenset()
