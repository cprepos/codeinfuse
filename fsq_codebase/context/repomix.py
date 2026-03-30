"""
Repomix-style output formatter for LLM consumption.

Generates a structured, minimized representation of code context
that is both human-readable and LLM-parseable.
"""

from pathlib import Path
from typing import Literal

from .extractor import ContextGraph, ContextNode


class RepomixFormatter:
    """
    Format context graphs as repomix-style output.

    Output format:
    - Structure section: tree view of files and symbols
    - Code section: actual source code with file headers
    """

    def __init__(
        self,
        show_structure: bool = True,
        show_line_numbers: bool = True,
        max_code_lines: int | None = None,
        indent: str = "  ",
    ):
        self.show_structure = show_structure
        self.show_line_numbers = show_line_numbers
        self.max_code_lines = max_code_lines
        self.indent = indent

    def format(self, graph: ContextGraph) -> str:
        """Format a context graph as repomix-style output."""
        sections = ["<context>"]

        if self.show_structure:
            sections.append("<structure>")
            sections.append(self._format_structure(graph))
            sections.append("</structure>")

        sections.append("<files>")
        sections.append(self._format_code(graph))
        sections.append("</files>")

        sections.append("</context>")

        return "\n".join(sections)

    def format_minimal(self, graph: ContextGraph) -> str:
        """Format with minimal overhead - just code blocks."""
        sections = []
        all_nodes = [graph.target] + graph.callers + graph.callees + graph.externals

        by_file: dict[str, list[ContextNode]] = {}
        for node in all_nodes:
            fp = node.entity.file_path
            if fp not in by_file:
                by_file[fp] = []
            by_file[fp].append(node)

        for file_path, nodes in sorted(by_file.items()):
            nodes.sort(key=lambda n: n.entity.start_line)
            for node in nodes:
                role_marker = self._get_role_marker(node.role)
                sections.append(f"# {file_path}:{node.entity.start_line}-{node.entity.end_line} {role_marker}")
                sections.append(node.source_code.rstrip())
                sections.append("")

        return "\n".join(sections)

    def format_signatures(self, graph: ContextGraph) -> str:
        """Format with signatures only - minimal tokens for LLM context."""
        sections = ["<context>"]

        if self.show_structure:
            sections.append("<structure>")
            sections.append(self._format_structure(graph))
            sections.append("</structure>")

        sections.append("<signatures>")

        all_nodes = [graph.target] + graph.callers + graph.callees + graph.externals
        by_file: dict[str, list[ContextNode]] = {}
        for node in all_nodes:
            fp = node.entity.file_path
            if fp not in by_file:
                by_file[fp] = []
            by_file[fp].append(node)

        for file_path, nodes in sorted(by_file.items()):
            try:
                rel_path = Path(file_path).relative_to(graph.project_root) if graph.project_root else Path(file_path).name
            except ValueError:
                rel_path = Path(file_path).name

            sections.append(f'<file path="{rel_path}">')
            nodes.sort(key=lambda n: n.entity.start_line)

            for node in nodes:
                sig = node.entity.signature or node.entity.name
                role = self._get_role_marker(node.role)
                line = node.entity.start_line
                sections.append(f"  {sig}  # L{line} {role}")

            sections.append("</file>")

        sections.append("</signatures>")
        sections.append("</context>")

        return "\n".join(sections)

    def _format_structure(self, graph: ContextGraph) -> str:
        """Format the structure tree section."""
        lines = []
        project_files: dict[str, list[ContextNode]] = {}
        external_files: dict[str, list[ContextNode]] = {}

        all_nodes = [graph.target] + graph.callers + graph.callees + graph.externals

        for node in all_nodes:
            if node.is_external:
                fp = node.entity.file_path
                if fp not in external_files:
                    external_files[fp] = []
                external_files[fp].append(node)
            else:
                fp = node.entity.file_path
                if fp not in project_files:
                    project_files[fp] = []
                project_files[fp].append(node)

        if project_files:
            lines.append("project/")
            lines.extend(self._format_file_tree(project_files, graph.project_root))

        if external_files:
            lines.append("external/")
            lines.extend(self._format_file_tree(external_files, ""))

        return "\n".join(lines)

    def _format_file_tree(self, files: dict[str, list[ContextNode]], root: str) -> list[str]:
        """Format files as a tree."""
        lines = []
        sorted_files = sorted(files.items())

        for i, (file_path, nodes) in enumerate(sorted_files):
            is_last_file = i == len(sorted_files) - 1
            file_prefix = "└── " if is_last_file else "├── "

            try:
                if root:
                    rel_path = Path(file_path).relative_to(root)
                else:
                    rel_path = Path(file_path).name
            except ValueError:
                rel_path = Path(file_path).name

            lines.append(f"{file_prefix}{rel_path}")

            nodes.sort(key=lambda n: n.entity.start_line)
            child_prefix = "    " if is_last_file else "│   "

            for j, node in enumerate(nodes):
                is_last_node = j == len(nodes) - 1
                node_prefix = "└── " if is_last_node else "├── "
                role_marker = self._get_role_marker(node.role)
                type_icon = self._get_type_icon(node.entity.type)
                lines.append(f"{child_prefix}{node_prefix}{type_icon} {node.entity.name} {role_marker}")

        return lines

    def _format_code(self, graph: ContextGraph) -> str:
        """Format the code section."""
        blocks = []
        ordered_nodes = []

        # Callers in reverse order (entry points first)
        callers_sorted = sorted(graph.callers, key=lambda n: -n.depth)
        ordered_nodes.extend(callers_sorted)
        ordered_nodes.append(graph.target)
        callees_sorted = sorted(graph.callees, key=lambda n: n.depth)
        ordered_nodes.extend(callees_sorted)
        ordered_nodes.extend(graph.externals)

        for node in ordered_nodes:
            blocks.append(self._format_node_block(node))

        return "\n".join(blocks)

    def _format_node_block(self, node: ContextNode) -> str:
        """Format a single node as a code block."""
        lines = []
        file_path = node.entity.file_path
        start = node.entity.start_line
        end = node.entity.end_line

        lines.append(f'<file path="{file_path}" lines="{start}-{end}">')

        code = node.source_code.rstrip()
        if self.max_code_lines and code.count("\n") > self.max_code_lines:
            code_lines = code.split("\n")
            code = "\n".join(code_lines[:self.max_code_lines])
            code += f"\n# ... ({len(code_lines) - self.max_code_lines} more lines)"

        if self.show_line_numbers:
            numbered_lines = []
            for i, line in enumerate(code.split("\n"), start=start):
                numbered_lines.append(f"{i:4d} | {line}")
            code = "\n".join(numbered_lines)

        lines.append(code)
        lines.append("</file>")
        lines.append("")

        return "\n".join(lines)

    def _get_role_marker(self, role: str) -> str:
        """Get a marker indicating the node's role."""
        return {"target": "[TARGET]", "caller": "[CALLER]", "callee": "[CALLEE]", "external": "[EXTERNAL]"}.get(role, "")

    def _get_type_icon(self, entity_type: str) -> str:
        """Get an ASCII icon for entity type."""
        return {"file": "[F]", "class": "[C]", "function": "[f]", "method": "[m]", "variable": "[v]"}.get(entity_type, "[?]")


def format_context_for_llm(graph: ContextGraph, style: Literal["full", "minimal", "paths"] = "full") -> str:
    """Convenience function to format context for LLM consumption."""
    if style == "paths":
        return "\n".join(sorted(graph.files_involved()))

    formatter = RepomixFormatter(show_structure=(style == "full"), show_line_numbers=(style == "full"))
    return formatter.format_minimal(graph) if style == "minimal" else formatter.format(graph)
