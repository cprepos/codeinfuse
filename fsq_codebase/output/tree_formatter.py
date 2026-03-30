"""
Tree output formatting for query results.
"""

from ..entities import CodeEntity, QueryResult, QueryResults


class TreeFormatter:
    """
    Format query results as a hierarchical tree.
    """

    def __init__(
        self,
        show_scores: bool = True,
        show_callers: bool = True,
        show_callees: bool = True,
        max_callers: int = 3,
        max_callees: int = 3,
    ):
        self.show_scores = show_scores
        self.show_callers = show_callers
        self.show_callees = show_callees
        self.max_callers = max_callers
        self.max_callees = max_callees

    def format(self, results: QueryResults) -> str:
        """Format results as a tree string."""
        if not results.results:
            return f"No results for: {results.query}"

        lines = [f"Query: {results.query}", ""]

        # Group by file
        by_file: dict[str, list[QueryResult]] = {}
        for result in results.results:
            file_path = result.entity.file_path
            if file_path not in by_file:
                by_file[file_path] = []
            by_file[file_path].append(result)

        for file_path, file_results in by_file.items():
            lines.append(f"{file_path}")

            for result in file_results:
                entity = result.entity
                indent = "    "

                # Entity line
                if entity.type == "class":
                    lines.append(f"{indent}class {entity.name}:")
                    indent = "        "
                elif entity.type in ("function", "method"):
                    sig = entity.signature or f"def {entity.name}(...)"
                    lines.append(f"{indent}{sig}")
                else:
                    lines.append(f"{indent}{entity.name}")

                # Score
                if self.show_scores:
                    lines.append(f"{indent}    [score: {result.score:.3f}, line: {entity.start_line}]")

                # Callers
                if self.show_callers and result.callers:
                    for caller_id in result.callers[: self.max_callers]:
                        lines.append(f"{indent}    \u2190 called by: {caller_id}")
                    if len(result.callers) > self.max_callers:
                        remaining = len(result.callers) - self.max_callers
                        lines.append(f"{indent}    \u2190 ... and {remaining} more")

                # Callees
                if self.show_callees and result.callees:
                    for callee_id in result.callees[: self.max_callees]:
                        lines.append(f"{indent}    \u2192 calls: {callee_id}")
                    if len(result.callees) > self.max_callees:
                        remaining = len(result.callees) - self.max_callees
                        lines.append(f"{indent}    \u2192 ... and {remaining} more")

                lines.append("")

        return "\n".join(lines)

    def format_compact(self, results: QueryResults) -> str:
        """Format results as a compact single-line list."""
        if not results.results:
            return f"No results for: {results.query}"

        lines = []
        for i, result in enumerate(results.results, 1):
            entity = result.entity
            score = f"[{result.score:.2f}]"
            location = f"{entity.file_path}:{entity.start_line}"
            lines.append(f"{i}. {score} {entity.qualified_name} ({location})")

        return "\n".join(lines)
