"""
fsq-codebase: Zero-config codebase indexer with FSQ embeddings.

Usage:
    from fsq_codebase import CodebaseIndex, FSQEmbedder

    # Index a codebase
    index = CodebaseIndex.create(".")
    results = index.query("add rate limiting", top_k=10)
    print(results.tree())

    # Or use the embedder directly
    embedder = FSQEmbedder.from_bundled("codet5plus-96d")
    embeddings = embedder.encode(["def hello(): pass", "function greet() {}"])
"""

__all__ = ["CodebaseIndex", "CodeEntity", "FSQEmbedder"]
__version__ = "0.4.1"


def __getattr__(name: str):
    """Lazy-load heavy modules on first access."""
    if name == "CodebaseIndex":
        from .index.core import CodebaseIndex
        return CodebaseIndex
    elif name == "CodeEntity":
        from .entities import CodeEntity
        return CodeEntity
    elif name == "FSQEmbedder":
        from .embedding.fsq_embedder import FSQEmbedder
        return FSQEmbedder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
