"""
Call graph construction using tree-sitter.

Builds a graph of call relationships between code entities.
"""

from pathlib import Path
from typing import NamedTuple

import tree_sitter
from tree_sitter import Node

from ..entities import CodeEntity
from ..parser.extractor import (
    LANGUAGE_EXTENSIONS,
    _get_language,
    _get_text,
)


class CallEdge(NamedTuple):
    """An edge representing a function call."""

    caller_id: str
    callee_name: str  # Name of the called function (may be qualified)
    line: int


class CallGraphBuilder:
    """Build call graph from parsed entities and source files."""

    def __init__(self, entities: list[CodeEntity]):
        self.entities = entities

        # Index entities for fast lookup
        self.by_id: dict[str, CodeEntity] = {e.id: e for e in entities}
        self.by_name: dict[str, list[CodeEntity]] = {}
        self.by_qualified: dict[str, CodeEntity] = {}

        for entity in entities:
            # Index by simple name
            if entity.name not in self.by_name:
                self.by_name[entity.name] = []
            self.by_name[entity.name].append(entity)

            # Index by qualified name
            self.by_qualified[entity.qualified_name] = entity

        # Graph: entity_id -> list of callee entity_ids
        self.callees: dict[str, list[str]] = {}
        # Reverse graph: entity_id -> list of caller entity_ids
        self.callers: dict[str, list[str]] = {}

    def build(self, source_dir: Path | str) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """
        Build the call graph by parsing source files.

        Returns (callers, callees) dicts mapping entity IDs to lists of entity IDs.
        """
        source_dir = Path(source_dir)

        # Initialize empty graphs
        for entity in self.entities:
            self.callees[entity.id] = []
            self.callers[entity.id] = []

        # Group entities by file
        entities_by_file: dict[str, list[CodeEntity]] = {}
        for entity in self.entities:
            if entity.file_path not in entities_by_file:
                entities_by_file[entity.file_path] = []
            entities_by_file[entity.file_path].append(entity)

        # Process each file
        for file_path, file_entities in entities_by_file.items():
            self._process_file(Path(file_path), file_entities)

        return self.callers, self.callees

    def _process_file(self, file_path: Path, file_entities: list[CodeEntity]):
        """Process a file to extract call relationships."""
        if not file_path.exists():
            return

        ext = file_path.suffix.lower()
        if ext not in LANGUAGE_EXTENSIONS:
            return

        lang_name = LANGUAGE_EXTENSIONS[ext]

        try:
            source = file_path.read_bytes()
            language = _get_language(lang_name)
            parser = tree_sitter.Parser(language)
            tree = parser.parse(source)
        except Exception:
            return

        # Build a map of line ranges to entities
        line_to_entity: dict[int, CodeEntity] = {}
        for entity in file_entities:
            if entity.type in ("function", "method"):
                for line in range(entity.start_line, entity.end_line + 1):
                    line_to_entity[line] = entity

        # Find all call expressions
        calls = self._find_calls(tree.root_node, source)

        # Resolve calls to entities
        for call_name, call_line in calls:
            # Find the caller (function containing this line)
            caller = line_to_entity.get(call_line)
            if not caller:
                continue

            # Try to resolve the callee
            callee = self._resolve_call(call_name, file_entities)
            if not callee:
                continue

            # Add edge
            if callee.id not in self.callees[caller.id]:
                self.callees[caller.id].append(callee.id)
            if caller.id not in self.callers[callee.id]:
                self.callers[callee.id].append(caller.id)

    def _find_calls(self, node: Node, source: bytes) -> list[tuple[str, int]]:
        """Find all function calls in an AST node."""
        calls = []

        if node.type in ("call", "call_expression"):
            # Get the function being called
            func_node = None
            for child in node.children:
                if child.type in ("identifier", "attribute", "member_expression"):
                    func_node = child
                    break
                elif child.type == "function":
                    # Anonymous function, skip
                    break

            if func_node:
                call_name = _get_text(func_node, source)
                call_line = node.start_point[0] + 1
                calls.append((call_name, call_line))

        # Recurse
        for child in node.children:
            calls.extend(self._find_calls(child, source))

        return calls

    def _resolve_call(
        self, call_name: str, file_entities: list[CodeEntity]
    ) -> CodeEntity | None:
        """
        Resolve a call name to an entity.

        Resolution order:
        1. Same file (local function/method)
        2. Qualified name match
        3. Simple name match (first found)
        """
        # Handle method calls like self.method or obj.method
        if "." in call_name:
            parts = call_name.split(".")
            simple_name = parts[-1]

            # Try qualified name
            if call_name in self.by_qualified:
                return self.by_qualified[call_name]

            # Try matching the simple name in same file first
            for entity in file_entities:
                if entity.name == simple_name and entity.type in ("function", "method"):
                    return entity

            # Try global simple name
            candidates = self.by_name.get(simple_name, [])
            for entity in candidates:
                if entity.type in ("function", "method"):
                    return entity
        else:
            # Simple name - prefer same file
            for entity in file_entities:
                if entity.name == call_name and entity.type in ("function", "method"):
                    return entity

            # Try global
            candidates = self.by_name.get(call_name, [])
            for entity in candidates:
                if entity.type in ("function", "method"):
                    return entity

        return None
