"""
Call graph traversal for context expansion.
"""

from ..entities import CodeEntity


def expand_context(
    entity_ids: list[str],
    callers: dict[str, list[str]],
    callees: dict[str, list[str]],
    depth: int = 1,
    direction: str = "both",
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """
    Expand context around entities via call graph.

    Args:
        entity_ids: Starting entity IDs
        callers: Dict of entity_id -> caller entity_ids
        callees: Dict of entity_id -> callee entity_ids
        depth: How many levels to expand (default 1)
        direction: "callers", "callees", or "both"

    Returns:
        (expanded_callers, expanded_callees) dicts for each input entity
    """
    result_callers: dict[str, list[str]] = {}
    result_callees: dict[str, list[str]] = {}

    for entity_id in entity_ids:
        # Expand callers
        if direction in ("callers", "both"):
            result_callers[entity_id] = _expand_direction(
                entity_id, callers, depth
            )
        else:
            result_callers[entity_id] = []

        # Expand callees
        if direction in ("callees", "both"):
            result_callees[entity_id] = _expand_direction(
                entity_id, callees, depth
            )
        else:
            result_callees[entity_id] = []

    return result_callers, result_callees


def _expand_direction(
    entity_id: str,
    graph: dict[str, list[str]],
    depth: int,
) -> list[str]:
    """Expand in one direction of the graph."""
    if depth <= 0:
        return []

    result = []
    visited = {entity_id}
    frontier = [entity_id]

    for _ in range(depth):
        next_frontier = []
        for current_id in frontier:
            for neighbor_id in graph.get(current_id, []):
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    result.append(neighbor_id)
                    next_frontier.append(neighbor_id)
        frontier = next_frontier

    return result


def get_transitive_closure(
    entity_id: str,
    graph: dict[str, list[str]],
    max_depth: int | None = None,
) -> set[str]:
    """
    Get all entities reachable from entity_id in the graph.

    Args:
        entity_id: Starting entity
        graph: Adjacency dict (entity_id -> list of neighbor IDs)
        max_depth: Maximum depth to traverse (None = unlimited)

    Returns:
        Set of all reachable entity IDs (excluding start)
    """
    visited = {entity_id}
    frontier = {entity_id}
    depth = 0

    while frontier:
        if max_depth is not None and depth >= max_depth:
            break

        next_frontier = set()
        for current_id in frontier:
            for neighbor_id in graph.get(current_id, []):
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    next_frontier.add(neighbor_id)

        frontier = next_frontier
        depth += 1

    visited.discard(entity_id)  # Remove starting entity
    return visited
