"""
Context extraction for LLM consumption.

Extracts complete dependency context for a target entity, including:
- All callers (who calls this function, traced to roots)
- All callees (what this function calls, traced to leaves)
- External package dependencies (resolved from site-packages)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ..entities import CodeEntity
from ..graph.traversal import get_transitive_closure
from .package_resolver import PackageResolver, ImportInfo


@dataclass
class ContextNode:
    """A node in the context graph."""

    entity: CodeEntity
    role: Literal["target", "caller", "callee", "external"]
    depth: int  # Distance from target (0 = target)
    source_code: str = ""  # Actual source code
    is_external: bool = False
    purl: str = ""  # Package URL for external dependencies (e.g., pkg:pypi/torch@2.0.0)


@dataclass
class ContextGraph:
    """
    Complete context graph for a target entity.

    Contains all callers, callees, and external dependencies
    organized for LLM consumption.
    """

    target: ContextNode
    callers: list[ContextNode] = field(default_factory=list)
    callees: list[ContextNode] = field(default_factory=list)
    externals: list[ContextNode] = field(default_factory=list)

    # Metadata
    project_root: str = ""
    num_files: int = 0
    packages: list[str] = field(default_factory=list)

    def all_nodes(self) -> list[ContextNode]:
        """Get all nodes in the graph."""
        return [self.target] + self.callers + self.callees + self.externals

    def files_involved(self) -> set[str]:
        """Get all unique file paths."""
        files = set()
        for node in self.all_nodes():
            if node.entity.file_path:
                files.add(node.entity.file_path)
        return files

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        def node_to_dict(node: ContextNode) -> dict:
            result = {
                "id": node.entity.id,
                "name": node.entity.name,
                "qualified_name": node.entity.qualified_name,
                "type": node.entity.type,
                "file_path": node.entity.file_path,
                "start_line": node.entity.start_line,
                "end_line": node.entity.end_line,
                "signature": node.entity.signature,
                "role": node.role,
                "depth": node.depth,
                "is_external": node.is_external,
            }
            if node.purl:
                result["purl"] = node.purl
            return result

        return {
            "target": node_to_dict(self.target),
            "callers": [node_to_dict(n) for n in self.callers],
            "callees": [node_to_dict(n) for n in self.callees],
            "externals": [node_to_dict(n) for n in self.externals],
            "metadata": {
                "project_root": self.project_root,
                "num_files": len(self.files_involved()),
                "num_entities": len(self.all_nodes()),
                "packages": self.packages,
            },
        }

    def to_tree_json(self) -> dict:
        """
        Convert to tree structure for visualization.

        Returns a hierarchical tree with the target at center,
        callers as ancestors, and callees as descendants.
        """
        def build_caller_tree(nodes: list[ContextNode], depth: int = 1) -> list[dict]:
            """Build tree of callers (reverse order - deepest first)."""
            level_nodes = [n for n in nodes if n.depth == depth]
            result = []
            for node in level_nodes:
                tree_node = {
                    "id": node.entity.id,
                    "name": node.entity.name,
                    "type": node.entity.type,
                    "qualified_name": node.entity.qualified_name,
                    "file_path": node.entity.file_path,
                    "line": node.entity.start_line,
                    "role": "caller",
                    "is_external": node.is_external,
                    "children": build_caller_tree(nodes, depth + 1),
                }
                if node.purl:
                    tree_node["purl"] = node.purl
                result.append(tree_node)
            return result

        def build_callee_tree(nodes: list[ContextNode], depth: int = 1) -> list[dict]:
            """Build tree of callees."""
            level_nodes = [n for n in nodes if n.depth == depth]
            result = []
            for node in level_nodes:
                tree_node = {
                    "id": node.entity.id,
                    "name": node.entity.name,
                    "type": node.entity.type,
                    "qualified_name": node.entity.qualified_name,
                    "file_path": node.entity.file_path,
                    "line": node.entity.start_line,
                    "role": "callee",
                    "is_external": node.is_external,
                    "children": build_callee_tree(nodes, depth + 1),
                }
                if node.purl:
                    tree_node["purl"] = node.purl
                result.append(tree_node)
            return result

        return {
            "id": self.target.entity.id,
            "name": self.target.entity.name,
            "type": self.target.entity.type,
            "qualified_name": self.target.entity.qualified_name,
            "file_path": self.target.entity.file_path,
            "line": self.target.entity.start_line,
            "role": "target",
            "is_external": False,
            "callers": build_caller_tree(self.callers),
            "callees": build_callee_tree(self.callees + self.externals),
        }


class ContextExtractor:
    """
    Extract complete context for a code entity.

    Given a target entity, traces:
    - All callers up to entry points (roots)
    - All callees down to leaves
    - External dependencies from installed packages
    """

    def __init__(
        self,
        entities: list[CodeEntity],
        callers: dict[str, list[str]],
        callees: dict[str, list[str]],
        source_dir: str | Path,
        include_externals: bool = True,
        include_stdlib: bool = False,
    ):
        """
        Initialize the context extractor.

        Args:
            entities: List of all code entities in the project
            callers: Dict mapping entity_id -> list of caller entity_ids
            callees: Dict mapping entity_id -> list of callee entity_ids
            source_dir: Project source directory
            include_externals: Whether to resolve external packages
            include_stdlib: Whether to include stdlib in externals
        """
        self.entities = entities
        self.callers = callers
        self.callees = callees
        self.source_dir = Path(source_dir)
        self.include_externals = include_externals

        # Build lookup indices
        self.by_id: dict[str, CodeEntity] = {e.id: e for e in entities}
        self.by_qualified: dict[str, CodeEntity] = {e.qualified_name: e for e in entities}
        self.by_file: dict[str, list[CodeEntity]] = {}
        for e in entities:
            if e.file_path not in self.by_file:
                self.by_file[e.file_path] = []
            self.by_file[e.file_path].append(e)

        # Package resolver for externals
        self.package_resolver = PackageResolver(include_stdlib=include_stdlib)

        # Track resolved externals
        self._external_cache: dict[str, ContextNode] = {}

    def extract(
        self,
        entity_id: str,
        max_depth: int | None = None,
    ) -> ContextGraph:
        """
        Extract complete context for an entity.

        Args:
            entity_id: Target entity ID
            max_depth: Maximum traversal depth (None = unlimited)

        Returns:
            ContextGraph with all related entities
        """
        entity = self.by_id.get(entity_id)
        if not entity:
            raise ValueError(f"Entity not found: {entity_id}")

        # Create target node
        target = ContextNode(
            entity=entity,
            role="target",
            depth=0,
            source_code=self._get_source(entity),
        )

        # Trace callers (who calls this)
        caller_ids = get_transitive_closure(entity_id, self.callers, max_depth)
        callers = self._build_caller_nodes(entity_id, caller_ids)

        # Trace callees (what this calls)
        callee_ids = get_transitive_closure(entity_id, self.callees, max_depth)
        callees = self._build_callee_nodes(entity_id, callee_ids)

        # Resolve external dependencies
        externals = []
        if self.include_externals:
            externals = self._resolve_externals(entity)

        # Build graph
        graph = ContextGraph(
            target=target,
            callers=callers,
            callees=callees,
            externals=externals,
            project_root=str(self.source_dir),
        )

        # Compute metadata
        graph.num_files = len(graph.files_involved())
        graph.packages = list(set(
            n.entity.qualified_name.split(".")[0]
            for n in externals
            if n.entity.qualified_name.startswith("external:")
        ))

        return graph

    def extract_by_name(
        self,
        qualified_name: str,
        max_depth: int | None = None,
    ) -> ContextGraph:
        """Extract context by qualified name."""
        entity = self.by_qualified.get(qualified_name)
        if not entity:
            raise ValueError(f"Entity not found: {qualified_name}")
        return self.extract(entity.id, max_depth)

    def _build_caller_nodes(
        self,
        target_id: str,
        caller_ids: set[str],
    ) -> list[ContextNode]:
        """Build caller nodes with depth information."""
        nodes = []
        depths = self._compute_depths(target_id, self.callers, caller_ids)

        for caller_id in caller_ids:
            entity = self.by_id.get(caller_id)
            if entity:
                nodes.append(ContextNode(
                    entity=entity,
                    role="caller",
                    depth=depths.get(caller_id, 1),
                    source_code=self._get_source(entity),
                ))

        # Sort by depth (closest first)
        nodes.sort(key=lambda n: n.depth)
        return nodes

    def _build_callee_nodes(
        self,
        target_id: str,
        callee_ids: set[str],
    ) -> list[ContextNode]:
        """Build callee nodes with depth information."""
        nodes = []
        depths = self._compute_depths(target_id, self.callees, callee_ids)

        for callee_id in callee_ids:
            entity = self.by_id.get(callee_id)
            if entity:
                nodes.append(ContextNode(
                    entity=entity,
                    role="callee",
                    depth=depths.get(callee_id, 1),
                    source_code=self._get_source(entity),
                ))

        # Sort by depth (closest first)
        nodes.sort(key=lambda n: n.depth)
        return nodes

    def _compute_depths(
        self,
        start_id: str,
        graph: dict[str, list[str]],
        target_ids: set[str],
    ) -> dict[str, int]:
        """Compute depth of each node from start."""
        depths = {}
        visited = {start_id}
        frontier = [start_id]
        depth = 0

        while frontier:
            depth += 1
            next_frontier = []
            for current_id in frontier:
                for neighbor_id in graph.get(current_id, []):
                    if neighbor_id not in visited and neighbor_id in target_ids:
                        visited.add(neighbor_id)
                        depths[neighbor_id] = depth
                        next_frontier.append(neighbor_id)
            frontier = next_frontier

        return depths

    def _get_source(self, entity: CodeEntity) -> str:
        """Get source code for an entity."""
        try:
            file_path = Path(entity.file_path)
            if not file_path.exists():
                return ""

            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                return "".join(lines[entity.start_line - 1:entity.end_line])
        except Exception:
            return ""

    def _resolve_externals(self, entity: CodeEntity) -> list[ContextNode]:
        """Resolve external dependencies for an entity."""
        externals = []
        file_path = Path(entity.file_path)

        if not file_path.exists() or file_path.suffix != ".py":
            return externals

        # Get imports from the file
        imports = self.package_resolver.extract_imports_from_file(file_path)

        # Get the entity's source to find which imports are actually used
        source = self._get_source(entity)

        for imp in imports:
            # Check if this import is used in the entity's source
            import_name = imp.alias or imp.name or imp.module.split(".")[-1]
            if import_name not in source:
                continue

            # Try to resolve the import
            if imp.name:
                # from module import name
                info = self.package_resolver.resolve(f"{imp.module}.{imp.name}")
                if info:
                    for ext_entity in info.entities:
                        if ext_entity.name == imp.name:
                            cache_key = f"{imp.module}.{imp.name}"
                            if cache_key not in self._external_cache:
                                self._external_cache[cache_key] = ContextNode(
                                    entity=ext_entity,
                                    role="external",
                                    depth=1,
                                    source_code=self.package_resolver.get_package_source(
                                        info.file_path,
                                        ext_entity.start_line,
                                        ext_entity.end_line,
                                    ),
                                    is_external=True,
                                    purl=info.purl,
                                )
                            externals.append(self._external_cache[cache_key])
                            break
            else:
                # import module
                info = self.package_resolver.resolve(imp.module)
                if info:
                    # Add all top-level entities from the module
                    for ext_entity in info.entities[:5]:  # Limit to avoid explosion
                        if ext_entity.type in ("function", "class"):
                            cache_key = f"{imp.module}.{ext_entity.name}"
                            if cache_key not in self._external_cache:
                                self._external_cache[cache_key] = ContextNode(
                                    entity=ext_entity,
                                    role="external",
                                    depth=1,
                                    source_code=self.package_resolver.get_package_source(
                                        info.file_path,
                                        ext_entity.start_line,
                                        ext_entity.end_line,
                                    ),
                                    is_external=True,
                                    purl=info.purl,
                                )
                            externals.append(self._external_cache[cache_key])

        return externals

    def get_full_tree(self) -> dict:
        """
        Get the full codebase tree structure.

        Returns a hierarchical representation of all entities
        organized by file → class → function/method.
        """
        tree = {
            "name": self.source_dir.name,
            "type": "project",
            "children": [],
        }

        # Group entities by file
        for file_path, entities in sorted(self.by_file.items()):
            # Skip if path doesn't exist (cleaned up file)
            rel_path = Path(file_path)
            try:
                rel_path = Path(file_path).relative_to(self.source_dir)
            except ValueError:
                rel_path = Path(file_path)

            file_node = {
                "id": entities[0].id if entities else None,
                "name": str(rel_path),
                "type": "file",
                "file_path": file_path,
                "children": [],
            }

            # Build hierarchy within file
            top_level = [e for e in entities if e.type != "file" and e.parent_id is None or (
                e.parent_id and self.by_id.get(e.parent_id, CodeEntity(
                    id="", type="file", name="", qualified_name="",
                    file_path="", start_line=0, end_line=0
                )).type == "file"
            )]

            for entity in top_level:
                entity_node = self._entity_to_tree_node(entity)
                file_node["children"].append(entity_node)

            tree["children"].append(file_node)

        return tree

    def _entity_to_tree_node(self, entity: CodeEntity) -> dict:
        """Convert an entity to a tree node with children."""
        node = {
            "id": entity.id,
            "name": entity.name,
            "type": entity.type,
            "qualified_name": entity.qualified_name,
            "file_path": entity.file_path,
            "line": entity.start_line,
            "signature": entity.signature,
            "children": [],
        }

        # Add children
        for child_id in entity.children_ids:
            child = self.by_id.get(child_id)
            if child:
                node["children"].append(self._entity_to_tree_node(child))

        return node
