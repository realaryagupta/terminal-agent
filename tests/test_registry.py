from __future__ import annotations

from terminal_agent.tools.base import MAX_TOOL_OUTPUT, Tool, ToolRegistry


def test_schemas_valid_openai_format(registry) -> None:
    schemas = registry.schemas()

    assert schemas
    for schema in schemas:
        assert schema["type"] == "function"
        function = schema["function"]
        assert function["name"]
        assert function["description"]
        assert function["parameters"]["type"] == "object"
        assert "required" in function["parameters"]


def test_names_unique(registry) -> None:
    names = registry.names()

    assert len(names) == len(set(names))
    assert {"read_file", "write_file", "run_bash"} <= set(names)


def test_execute_unknown_tool(registry) -> None:
    result = registry.execute("does_not_exist", {})

    assert result.ok is False
    assert "does_not_exist" in result.output


def test_execute_catches_exceptions() -> None:
    registry = ToolRegistry()

    def explode(**_: object) -> str:
        raise RuntimeError("boom")

    registry.register(
        Tool(
            name="explode",
            description="Explode",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=explode,
        )
    )

    result = registry.execute("explode", {})

    assert result.ok is False
    assert "boom" in result.output


def test_truncation() -> None:
    registry = ToolRegistry()

    def huge(**_: object) -> str:
        return "A" * 50_000 + "B" * 50_000

    registry.register(
        Tool(
            name="huge",
            description="Huge output",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=huge,
        )
    )

    result = registry.execute("huge", {})

    assert result.ok is True
    assert "truncated" in result.output
    assert result.output.startswith("A" * 100)
    assert result.output.endswith("B" * 100)
    assert len(result.output) <= MAX_TOOL_OUTPUT + 100


def test_subset(registry) -> None:
    subset = registry.subset(["read_file"])

    assert subset.names() == ["read_file"]
    assert len(subset.schemas()) == 1
