"""
Persistent FSQ search server (stdin/stdout JSON-RPC).

Keeps the model and index loaded in memory for fast queries.
Communicates via line-delimited JSON over stdin/stdout.

Usage:
    python -m fsq_codebase.server --index /path/to/index
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

# Global state
_index = None
_index_path: Optional[str] = None
_context_extractor = None
_dep_index = None  # DependencyIndex for external packages


def handle_load(params: dict) -> dict:
    """Load an index from disk."""
    global _index, _index_path, _dep_index

    from . import CodebaseIndex
    from .index import DependencyIndex

    path = Path(params["index_path"])
    if not path.exists():
        return {"error": f"Index not found: {path}"}

    # Use CPU for server mode to avoid GPU memory issues
    device = params.get("device", "cpu")

    t0 = time.perf_counter()
    _index = CodebaseIndex.load(path, device=device)

    # Warmup query to load model
    _ = _index.query("warmup", top_k=1)

    load_time_ms = (time.perf_counter() - t0) * 1000
    _index_path = str(path)

    # Start background dependency indexing
    source_dir = _index.metadata.get("source_dir")
    if source_dir and _index._embedder:
        _dep_index = DependencyIndex(_index._embedder)
        discovered = _dep_index.discover_from_codebase(source_dir)
        _dep_index.start_background_indexing()
        num_deps = len(discovered)
    else:
        num_deps = 0

    return {
        "status": "loaded",
        "index_path": _index_path,
        "num_entities": len(_index),
        "num_dependencies": num_deps,
        "load_time_ms": load_time_ms,
    }


def handle_search(params: dict) -> dict:
    """Search the loaded index."""
    global _index, _dep_index

    if _index is None:
        return {"error": "No index loaded"}

    t0 = time.perf_counter()
    top_k = params.get("top_k", 10)
    include_deps = params.get("include_deps", False)

    results = _index.query(
        params["query"],
        top_k=top_k,
        filter_types=params.get("filter_types"),
    )
    query_time_ms = (time.perf_counter() - t0) * 1000

    response = {
        "results": [
            {
                "id": r.entity.id,
                "file_path": r.entity.file_path,
                "name": r.entity.name,
                "qualified_name": r.entity.qualified_name,
                "start_line": r.entity.start_line,
                "end_line": r.entity.end_line,
                "score": r.score,
                "signature": r.entity.signature,
                "callers": r.callers[:5],
                "callees": r.callees[:5],
                "source": "local",
            }
            for r in results.results
        ],
        "query_time_ms": query_time_ms,
    }

    # Include dependency results if requested
    if include_deps and _dep_index is not None and _index._embedder is not None:
        query_emb = _index._embedder.encode(params["query"])
        dep_results, pending = _dep_index.search(query_emb, top_k=top_k)

        for idx, score in dep_results:
            entity = _dep_index.entities[idx]
            response["results"].append({
                "id": entity.id,
                "file_path": entity.file_path,
                "name": entity.name,
                "qualified_name": entity.qualified_name,
                "start_line": entity.start_line,
                "end_line": entity.end_line,
                "score": score,
                "signature": entity.signature,
                "callers": [],
                "callees": [],
                "source": "dependency",
            })

        # Sort combined results by score
        response["results"].sort(key=lambda x: x["score"], reverse=True)
        response["results"] = response["results"][:top_k]
        response["pending_deps"] = pending

    return response


def handle_status(params: dict) -> dict:
    """Get server status."""
    global _index, _index_path

    if _index is None:
        return {"status": "no_index", "num_entities": 0}

    return {
        "status": "ready",
        "index_path": _index_path,
        "num_entities": len(_index),
    }


def handle_reindex_files(params: dict) -> dict:
    """Incrementally reindex specific files."""
    global _index, _index_path

    if _index is None:
        return {"error": "No index loaded"}

    files = params.get("files", [])
    if not files:
        return {"error": "No files specified"}

    t0 = time.perf_counter()

    updated = 0
    added = 0
    errors = []

    for file_path in files:
        try:
            path = Path(file_path)
            if not path.exists():
                continue

            # Check if file already in index
            existing = _index.get_by_file(file_path)
            if existing:
                # Remove old entries for this file
                _index.remove_file(file_path)
                updated += 1
            else:
                added += 1

            # Parse and add new entries
            _index.add_file(file_path)

        except Exception as e:
            errors.append({"file": file_path, "error": str(e)})

    # Save updated index
    if _index_path and (updated > 0 or added > 0):
        _index.save(Path(_index_path))

    reindex_time_ms = (time.perf_counter() - t0) * 1000

    return {
        "status": "ok",
        "updated": updated,
        "added": added,
        "errors": errors,
        "reindex_time_ms": reindex_time_ms,
    }


def handle_delete_file(params: dict) -> dict:
    """Remove a file from the index."""
    global _index, _index_path

    if _index is None:
        return {"error": "No index loaded"}

    file_path = params.get("file_path")
    if not file_path:
        return {"error": "No file_path specified"}

    removed = _index.remove_file(file_path)

    # Save updated index
    if _index_path and removed > 0:
        _index.save(Path(_index_path))

    return {
        "status": "ok",
        "removed": removed,
    }


def _get_context_extractor():
    """Get or create the context extractor."""
    global _index, _context_extractor

    if _index is None:
        return None

    if _context_extractor is None:
        from .context import ContextExtractor

        source_dir = _index.metadata.get("source_dir", ".")
        _context_extractor = ContextExtractor(
            entities=_index.entities,
            callers=_index.callers,
            callees=_index.callees,
            source_dir=source_dir,
            include_externals=True,
            include_stdlib=False,
        )

    return _context_extractor


def handle_extract_context(params: dict) -> dict:
    """
    Extract full context for an entity.

    Params:
        entity_id: Target entity ID
        max_depth: Maximum traversal depth (null = unlimited)
        format: Output format ("repomix", "tree", "paths", "all")
        include_externals: Whether to include external packages

    Returns:
        repomix: Repomix-style formatted text
        tree: Tree JSON for visualization
        paths: List of file paths
        metadata: Context metadata
    """
    global _index

    if _index is None:
        return {"error": "No index loaded"}

    entity_id = params.get("entity_id")
    if not entity_id:
        return {"error": "No entity_id specified"}

    max_depth = params.get("max_depth")
    output_format = params.get("format", "all")

    t0 = time.perf_counter()

    try:
        extractor = _get_context_extractor()
        if extractor is None:
            return {"error": "Failed to create context extractor"}

        graph = extractor.extract(entity_id, max_depth=max_depth)

        result = {
            "metadata": graph.to_dict()["metadata"],
            "extract_time_ms": (time.perf_counter() - t0) * 1000,
        }

        if output_format in ("repomix", "all"):
            from .context import RepomixFormatter
            formatter = RepomixFormatter()
            result["repomix"] = formatter.format(graph)

        if output_format in ("tree", "all"):
            result["tree"] = graph.to_tree_json()

        if output_format in ("paths", "all"):
            result["paths"] = list(graph.files_involved())

        return result

    except ValueError as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"Extract failed: {e}"}


def handle_get_tree(params: dict) -> dict:
    """
    Get the full codebase tree structure.

    Params:
        root: Optional root entity ID (null = full codebase)

    Returns:
        tree: Hierarchical tree structure
    """
    global _index

    if _index is None:
        return {"error": "No index loaded"}

    t0 = time.perf_counter()

    try:
        extractor = _get_context_extractor()
        if extractor is None:
            return {"error": "Failed to create context extractor"}

        tree = extractor.get_full_tree()

        return {
            "tree": tree,
            "num_files": len(_index.by_file),
            "num_entities": len(_index.entities),
            "build_time_ms": (time.perf_counter() - t0) * 1000,
        }

    except Exception as e:
        return {"error": f"Get tree failed: {e}"}


def handle_get_entity(params: dict) -> dict:
    """
    Get details for a specific entity.

    Params:
        entity_id: Entity ID

    Returns:
        entity: Entity details with source code
    """
    global _index

    if _index is None:
        return {"error": "No index loaded"}

    entity_id = params.get("entity_id")
    if not entity_id:
        return {"error": "No entity_id specified"}

    entity = _index.get_entity(entity_id)
    if not entity:
        return {"error": f"Entity not found: {entity_id}"}

    # Get source code
    source = ""
    try:
        with open(entity.file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            source = "".join(lines[entity.start_line - 1:entity.end_line])
    except Exception:
        pass

    # Get callers/callees
    callers = _index.callers.get(entity_id, [])
    callees = _index.callees.get(entity_id, [])

    return {
        "entity": {
            "id": entity.id,
            "type": entity.type,
            "name": entity.name,
            "qualified_name": entity.qualified_name,
            "file_path": entity.file_path,
            "start_line": entity.start_line,
            "end_line": entity.end_line,
            "signature": entity.signature,
            "docstring": entity.docstring,
            "source": source,
            "callers": callers[:10],
            "callees": callees[:10],
        }
    }


def handle_search_deps(params: dict) -> dict:
    """
    Search dependencies (external packages).

    Params:
        query: Search query text
        top_k: Number of results

    Returns:
        results: Matched entities from indexed dependencies
        pending: Packages still being indexed
    """
    global _index, _dep_index

    if _index is None:
        return {"error": "No index loaded"}

    if _dep_index is None:
        return {"results": [], "pending": [], "message": "Dependency indexing not started"}

    query = params.get("query", "")
    top_k = params.get("top_k", 10)

    # Encode query
    if _index._embedder is None:
        return {"error": "No embedder available"}

    query_emb = _index._embedder.encode(query)

    # Search dependencies
    results, pending = _dep_index.search(query_emb, top_k=top_k)

    return {
        "results": [
            {
                "entity": {
                    "id": _dep_index.entities[idx].id,
                    "name": _dep_index.entities[idx].name,
                    "qualified_name": _dep_index.entities[idx].qualified_name,
                    "type": _dep_index.entities[idx].type,
                    "file_path": _dep_index.entities[idx].file_path,
                    "start_line": _dep_index.entities[idx].start_line,
                    "signature": _dep_index.entities[idx].signature,
                },
                "score": score,
            }
            for idx, score in results
        ],
        "pending": pending,
    }


def handle_promote_package(params: dict) -> dict:
    """
    Promote a package to high priority for indexing.

    Call this when user clicks on an unindexed dependency result.
    """
    global _dep_index

    if _dep_index is None:
        return {"error": "Dependency indexing not started"}

    package_name = params.get("package")
    if not package_name:
        return {"error": "No package specified"}

    _dep_index.promote_package(package_name)

    status = _dep_index.get_package_status(package_name)
    return {
        "status": "promoted",
        "package": package_name,
        "current_status": status.status if status else "unknown",
    }


def handle_dep_status(params: dict) -> dict:
    """
    Get dependency indexing status.

    Returns status of all discovered packages.
    """
    global _dep_index

    if _dep_index is None:
        return {"error": "Dependency indexing not started"}

    all_status = _dep_index.get_all_status()
    stats = _dep_index.stats()

    return {
        "stats": stats,
        "packages": {
            name: {
                "status": s.status,
                "priority": s.priority,
                "num_entities": s.num_entities,
                "error": s.error,
            }
            for name, s in all_status.items()
        },
    }


def handle_index_package(params: dict) -> dict:
    """
    Immediately index a specific package (blocking).

    Use when user explicitly requests a package.
    """
    global _dep_index

    if _dep_index is None:
        return {"error": "Dependency indexing not started"}

    package_name = params.get("package")
    if not package_name:
        return {"error": "No package specified"}

    t0 = time.perf_counter()
    num_entities = _dep_index.index_package_sync(package_name)
    index_time_ms = (time.perf_counter() - t0) * 1000

    return {
        "status": "indexed" if num_entities > 0 else "failed",
        "package": package_name,
        "num_entities": num_entities,
        "index_time_ms": index_time_ms,
    }


HANDLERS = {
    "load": handle_load,
    "search": handle_search,
    "status": handle_status,
    "reindex_files": handle_reindex_files,
    "delete_file": handle_delete_file,
    "extract_context": handle_extract_context,
    "get_tree": handle_get_tree,
    "get_entity": handle_get_entity,
    # Dependency indexing
    "search_deps": handle_search_deps,
    "promote_package": handle_promote_package,
    "dep_status": handle_dep_status,
    "index_package": handle_index_package,
}


def main():
    parser = argparse.ArgumentParser(description="FSQ Search Server")
    parser.add_argument("--index", "-i", help="Index file to load on startup")
    args = parser.parse_args()

    # Pre-load index if specified
    if args.index:
        result = handle_load({"index_path": args.index})
        # Send ready message
        print(json.dumps({"type": "ready", **result}), flush=True)
    else:
        print(json.dumps({"type": "ready", "status": "no_index"}), flush=True)

    # Main loop: read JSON lines from stdin, write responses to stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
            method = request.get("method")
            params = request.get("params", {})
            req_id = request.get("id")

            if method in HANDLERS:
                result = HANDLERS[method](params)
                response = {"id": req_id, "result": result}
            else:
                response = {"id": req_id, "error": f"Unknown method: {method}"}

        except json.JSONDecodeError as e:
            response = {"error": f"Invalid JSON: {e}"}
        except Exception as e:
            response = {"id": request.get("id"), "error": str(e)}

        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
