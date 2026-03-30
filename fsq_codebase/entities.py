"""
Code entity definitions for fsq-codebase.
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class CodeEntity:
    """A code entity (file, class, function, etc.)."""

    id: str
    type: Literal["file", "class", "function", "method", "variable"]
    name: str
    qualified_name: str  # Full path: module.Class.method
    file_path: str
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str | None = None
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "qualified_name": self.qualified_name,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "signature": self.signature,
            "docstring": self.docstring,
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CodeEntity":
        """Create from dictionary."""
        return cls(**data)

    def embedding_text(self) -> str:
        """Text representation for embedding."""
        parts = [self.signature or self.qualified_name]
        if self.docstring:
            parts.append(self.docstring)
        return "\n".join(parts)


@dataclass
class QueryResult:
    """A single query result with relevance score."""

    entity: CodeEntity
    score: float
    callers: list[str] = field(default_factory=list)  # Entity IDs that call this
    callees: list[str] = field(default_factory=list)  # Entity IDs this calls


@dataclass
class QueryResults:
    """Collection of query results with formatting."""

    query: str
    results: list[QueryResult]

    def tree(self, show_callers: bool = True, show_callees: bool = True) -> str:
        """Format results as a hierarchical tree."""
        lines = []

        for result in self.results:
            entity = result.entity

            # File header
            lines.append(f"{entity.file_path}")

            # Entity with indentation based on type
            indent = "    "
            if entity.type == "class":
                lines.append(f"{indent}class {entity.name}:")
                indent = "        "

            if entity.type in ("function", "method"):
                sig = entity.signature or f"def {entity.name}(...)"
                lines.append(f"{indent}{sig}")
                lines.append(f"{indent}  [score: {result.score:.3f}]")

            # Show callers
            if show_callers and result.callers:
                for caller_id in result.callers[:3]:  # Limit to 3
                    lines.append(f"{indent}  \u2190 called by: {caller_id}")

            # Show callees
            if show_callees and result.callees:
                for callee_id in result.callees[:3]:  # Limit to 3
                    lines.append(f"{indent}  \u2192 calls: {callee_id}")

            lines.append("")  # Blank line between results

        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results)
