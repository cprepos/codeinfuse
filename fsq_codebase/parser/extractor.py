"""
Entity extraction using tree-sitter.

Extracts code entities (functions, classes, methods) from source files.
"""

import hashlib
import sys
from pathlib import Path
from typing import Iterator

import tree_sitter
from tree_sitter import Language, Parser, Tree, Node

from ..entities import CodeEntity

# Language mappings
LANGUAGE_EXTENSIONS = {
    ".py": "python",
    ".pyx": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".php": "php",
}


def _get_language(lang_name: str) -> Language:
    """Load a tree-sitter language."""
    if lang_name == "python":
        import tree_sitter_python
        return Language(tree_sitter_python.language())
    elif lang_name == "javascript":
        import tree_sitter_javascript
        return Language(tree_sitter_javascript.language())
    elif lang_name == "typescript":
        import tree_sitter_typescript
        return Language(tree_sitter_typescript.language_typescript())
    elif lang_name == "go":
        import tree_sitter_go
        return Language(tree_sitter_go.language())
    elif lang_name == "rust":
        import tree_sitter_rust
        return Language(tree_sitter_rust.language())
    elif lang_name == "ruby":
        import tree_sitter_ruby
        return Language(tree_sitter_ruby.language())
    elif lang_name == "java":
        import tree_sitter_java
        return Language(tree_sitter_java.language())
    elif lang_name == "c":
        import tree_sitter_c
        return Language(tree_sitter_c.language())
    elif lang_name == "cpp":
        import tree_sitter_cpp
        return Language(tree_sitter_cpp.language())
    elif lang_name == "php":
        import tree_sitter_php
        return Language(tree_sitter_php.language_php())
    else:
        raise ValueError(f"Unknown language: {lang_name}")


def _make_id(file_path: str, name: str, start_line: int) -> str:
    """Generate a unique ID for an entity."""
    content = f"{file_path}:{name}:{start_line}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _get_text(node: Node, source: bytes) -> str:
    """Extract text from a node."""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _get_docstring(node: Node, source: bytes) -> str | None:
    """Extract docstring from a function/class node."""
    # Look for first expression_statement child containing a string
    body = None
    for child in node.children:
        if child.type in ("block", "body", "function_body", "class_body"):
            body = child
            break

    if body is None:
        return None

    for child in body.children:
        if child.type == "expression_statement":
            for subchild in child.children:
                if subchild.type in ("string", "string_literal"):
                    text = _get_text(subchild, source)
                    # Strip quotes
                    if text.startswith('"""') or text.startswith("'''"):
                        return text[3:-3].strip()
                    elif text.startswith('"') or text.startswith("'"):
                        return text[1:-1].strip()
        # First non-comment child that's not a docstring - stop looking
        elif child.type not in ("comment", "pass_statement"):
            break

    return None


class EntityExtractor:
    """Extract code entities from source files using tree-sitter."""

    def __init__(self):
        self._parsers: dict[str, Parser] = {}
        self._languages: dict[str, Language] = {}

    def _get_parser(self, lang_name: str) -> Parser:
        """Get or create a parser for a language."""
        if lang_name not in self._parsers:
            language = _get_language(lang_name)
            parser = Parser(language)
            self._parsers[lang_name] = parser
            self._languages[lang_name] = language
        return self._parsers[lang_name]

    def extract_file(self, file_path: Path | str) -> list[CodeEntity]:
        """Extract entities from a single file."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext not in LANGUAGE_EXTENSIONS:
            return []

        lang_name = LANGUAGE_EXTENSIONS[ext]

        try:
            source = file_path.read_bytes()
            parser = self._get_parser(lang_name)
            tree = parser.parse(source)
        except Exception as e:
            print(f"Failed to parse {file_path}: {e}", file=sys.stderr)
            return []

        entities = []
        file_str = str(file_path)

        # Create file entity
        file_entity = CodeEntity(
            id=_make_id(file_str, file_path.name, 0),
            type="file",
            name=file_path.name,
            qualified_name=file_str,
            file_path=file_str,
            start_line=1,
            end_line=source.count(b"\n") + 1,
            signature=f"# {file_path.name}",
        )
        entities.append(file_entity)

        # Extract functions and classes
        self._extract_entities(
            tree.root_node,
            source,
            file_str,
            entities,
            parent_id=file_entity.id,
            qualified_prefix=file_path.stem,
        )

        # Update file entity's children
        file_entity.children_ids = [
            e.id for e in entities if e.parent_id == file_entity.id
        ]

        return entities

    def _extract_entities(
        self,
        node: Node,
        source: bytes,
        file_path: str,
        entities: list[CodeEntity],
        parent_id: str | None,
        qualified_prefix: str,
    ):
        """Recursively extract entities from AST nodes."""
        for child in node.children:
            entity = None

            # Function definitions (Python, JS, etc.)
            if child.type in (
                "function_definition",  # Python
                "function_declaration",  # JS, Go, C
                "method_definition",  # JS class methods
                "function_item",  # Rust
                "method_declaration",  # Java
            ):
                entity = self._extract_function(
                    child, source, file_path, parent_id, qualified_prefix
                )

            # Class definitions
            elif child.type in (
                "class_definition",  # Python
                "class_declaration",  # JS, Java
                "struct_item",  # Rust
                "impl_item",  # Rust
            ):
                entity = self._extract_class(
                    child, source, file_path, parent_id, qualified_prefix
                )

            if entity:
                entities.append(entity)
                # Recursively extract from class body
                self._extract_entities(
                    child,
                    source,
                    file_path,
                    entities,
                    parent_id=entity.id,
                    qualified_prefix=entity.qualified_name,
                )

                # Update parent's children list
                for e in entities:
                    if e.id == parent_id:
                        e.children_ids.append(entity.id)
                        break
            else:
                # Continue searching in non-entity nodes
                self._extract_entities(
                    child, source, file_path, entities, parent_id, qualified_prefix
                )

    def _extract_function(
        self,
        node: Node,
        source: bytes,
        file_path: str,
        parent_id: str | None,
        qualified_prefix: str,
    ) -> CodeEntity | None:
        """Extract a function entity from a node."""
        # Find name node
        name = None
        for child in node.children:
            if child.type in ("identifier", "name", "property_identifier"):
                name = _get_text(child, source)
                break

        if not name:
            return None

        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1

        # Build signature from first line
        first_line = source[node.start_byte:].split(b"\n")[0]
        signature = first_line.decode("utf-8", errors="replace").strip()

        # Determine if method or function
        entity_type = "method" if parent_id and "class" in str(parent_id) else "function"

        return CodeEntity(
            id=_make_id(file_path, name, start_line),
            type=entity_type,
            name=name,
            qualified_name=f"{qualified_prefix}.{name}",
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            signature=signature,
            docstring=_get_docstring(node, source),
            parent_id=parent_id,
        )

    def _extract_class(
        self,
        node: Node,
        source: bytes,
        file_path: str,
        parent_id: str | None,
        qualified_prefix: str,
    ) -> CodeEntity | None:
        """Extract a class entity from a node."""
        # Find name node
        name = None
        for child in node.children:
            if child.type in ("identifier", "name", "type_identifier"):
                name = _get_text(child, source)
                break

        if not name:
            return None

        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1

        # Build signature from first line
        first_line = source[node.start_byte:].split(b"\n")[0]
        signature = first_line.decode("utf-8", errors="replace").strip()

        return CodeEntity(
            id=_make_id(file_path, name, start_line),
            type="class",
            name=name,
            qualified_name=f"{qualified_prefix}.{name}",
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            signature=signature,
            docstring=_get_docstring(node, source),
            parent_id=parent_id,
        )

    def extract_directory(
        self,
        directory: Path | str,
        exclude_dirs: set[str] | None = None,
    ) -> list[CodeEntity]:
        """Extract entities from all files in a directory."""
        directory = Path(directory)
        exclude_dirs = exclude_dirs or {
            ".git", "__pycache__", "node_modules", ".venv", "venv",
            "build", "dist", ".tox", ".pytest_cache", ".mypy_cache",
        }

        entities = []

        for file_path in directory.rglob("*"):
            # Skip excluded directories
            if any(part in exclude_dirs for part in file_path.parts):
                continue

            if file_path.is_file() and file_path.suffix.lower() in LANGUAGE_EXTENSIONS:
                file_entities = self.extract_file(file_path)
                entities.extend(file_entities)

        return entities
