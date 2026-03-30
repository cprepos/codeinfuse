"""
Context extraction for LLM consumption.

Extracts relevant code context from a codebase, including:
- Full call graph traversal (callers and callees)
- External package resolution from site-packages
- Repomix-style output formatting
"""

from .extractor import ContextExtractor, ContextGraph
from .package_resolver import PackageResolver, PackageInfo
from .repomix import RepomixFormatter

__all__ = [
    "ContextExtractor",
    "ContextGraph",
    "PackageResolver",
    "PackageInfo",
    "RepomixFormatter",
]
