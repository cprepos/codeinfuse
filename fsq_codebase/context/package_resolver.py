"""
Python package resolution for external dependencies.

Resolves import paths to installed packages and parses their source.
"""

import ast
import importlib.metadata
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from ..entities import CodeEntity
from ..parser.extractor import EntityExtractor, _make_id


@dataclass
class PackageInfo:
    """Information about a resolved package."""

    name: str  # Package name (e.g., "requests")
    module_path: str  # Import path (e.g., "requests.api")
    file_path: str  # Absolute path to source file
    is_stdlib: bool  # True if part of Python stdlib
    version: str = ""  # Package version (e.g., "2.28.0")
    entities: list[CodeEntity] = field(default_factory=list)

    @property
    def purl(self) -> str:
        """Get Package URL (purl) for this package."""
        if self.is_stdlib:
            return f"pkg:python/stdlib/{self.name}"
        if self.version:
            return f"pkg:pypi/{self.name}@{self.version}"
        return f"pkg:pypi/{self.name}"


@dataclass
class ImportInfo:
    """Information about an import statement."""

    module: str  # Full module path (e.g., "requests.api")
    name: str | None  # Imported name (e.g., "get" from "from requests import get")
    alias: str | None  # Alias (e.g., "r" from "import requests as r")
    line: int


class PackageResolver:
    """
    Resolve Python imports to their source files.

    Supports:
    - Installed packages (site-packages)
    - Standard library (if include_stdlib=True)
    - Caching of parsed packages
    """

    def __init__(self, include_stdlib: bool = False):
        self.include_stdlib = include_stdlib
        self._site_packages = self._find_site_packages()
        self._stdlib_path = self._find_stdlib()
        self._cache: dict[str, PackageInfo | None] = {}
        self._extractor = EntityExtractor()

    def _find_site_packages(self) -> list[Path]:
        """Find all site-packages directories."""
        paths = []
        for path in sys.path:
            p = Path(path)
            if p.exists() and "site-packages" in str(p):
                paths.append(p)
        return paths

    def _find_stdlib(self) -> Path | None:
        """Find Python standard library path."""
        # Standard library is typically in lib/pythonX.Y
        for path in sys.path:
            p = Path(path)
            if p.exists() and p.name.startswith("python") and "site-packages" not in str(p):
                return p
        return None

    def _is_stdlib_module(self, module_name: str) -> bool:
        """Check if a module is part of the standard library."""
        try:
            spec = importlib.util.find_spec(module_name.split(".")[0])
            if spec is None or spec.origin is None:
                return False
            origin = Path(spec.origin)
            # Stdlib modules are in the Python lib directory, not site-packages
            return "site-packages" not in str(origin)
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    def resolve(self, import_path: str) -> PackageInfo | None:
        """
        Resolve an import path to package info.

        Args:
            import_path: Full import path (e.g., "requests.api.get")

        Returns:
            PackageInfo with parsed entities, or None if not found
        """
        # Check cache
        if import_path in self._cache:
            return self._cache[import_path]

        # Try to find the module
        parts = import_path.split(".")
        module_path = None
        file_path = None

        # Try progressively shorter paths
        for i in range(len(parts), 0, -1):
            try_path = ".".join(parts[:i])
            try:
                spec = importlib.util.find_spec(try_path)
                if spec and spec.origin and spec.origin.endswith(".py"):
                    module_path = try_path
                    file_path = spec.origin
                    break
            except (ImportError, ModuleNotFoundError, ValueError):
                continue

        if not file_path:
            self._cache[import_path] = None
            return None

        file_path_obj = Path(file_path)
        is_stdlib = self._is_stdlib_module(module_path)

        # Skip stdlib if not requested
        if is_stdlib and not self.include_stdlib:
            self._cache[import_path] = None
            return None

        # Parse the module
        entities = self._extractor.extract_file(file_path_obj)

        # Mark entities as external
        for entity in entities:
            entity.qualified_name = f"external:{module_path}.{entity.name}"

        # Get package version
        version = ""
        if not is_stdlib:
            try:
                version = importlib.metadata.version(parts[0])
            except importlib.metadata.PackageNotFoundError:
                pass

        info = PackageInfo(
            name=parts[0],
            module_path=module_path,
            file_path=str(file_path_obj),
            is_stdlib=is_stdlib,
            version=version,
            entities=entities,
        )

        self._cache[import_path] = info
        return info

    def resolve_symbol(self, import_path: str, symbol_name: str) -> CodeEntity | None:
        """
        Resolve a specific symbol from an import.

        Args:
            import_path: Module path (e.g., "requests.api")
            symbol_name: Symbol name (e.g., "get")

        Returns:
            CodeEntity for the symbol, or None if not found
        """
        info = self.resolve(import_path)
        if not info:
            return None

        # Find the symbol in entities
        for entity in info.entities:
            if entity.name == symbol_name:
                return entity

        return None

    def extract_imports(self, source_code: str) -> list[ImportInfo]:
        """
        Extract all imports from Python source code.

        Args:
            source_code: Python source code string

        Returns:
            List of ImportInfo objects
        """
        imports = []

        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return imports

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(ImportInfo(
                        module=alias.name,
                        name=None,
                        alias=alias.asname,
                        line=node.lineno,
                    ))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    imports.append(ImportInfo(
                        module=module,
                        name=alias.name,
                        alias=alias.asname,
                        line=node.lineno,
                    ))

        return imports

    def extract_imports_from_file(self, file_path: Path | str) -> list[ImportInfo]:
        """Extract imports from a Python file."""
        file_path = Path(file_path)
        if not file_path.exists() or file_path.suffix != ".py":
            return []

        try:
            source = file_path.read_text(encoding="utf-8")
            return self.extract_imports(source)
        except Exception:
            return []

    def get_package_source(self, file_path: str, start_line: int, end_line: int) -> str:
        """Get source code snippet from a package file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                return "".join(lines[start_line - 1:end_line])
        except Exception:
            return ""

    def clear_cache(self):
        """Clear the resolution cache."""
        self._cache.clear()
