# Codebase Index: FSQ-Powered Code Understanding

## Vision

Given a coding instruction (e.g., "add rate limiting to the API"), instantly find all relevant code entities and their full dependency paths to help an LLM understand the impact of changes.

**Key insight:** FSQ's 10.7x compression + 2.7x faster search means we can index entire codebases in VRAM for sub-millisecond retrieval.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CODEBASE INDEX                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│  │  tree-sitter │───▶│  Hierarchical │───▶│  FSQ Embeddings     │   │
│  │  AST Parser  │    │  Code Units   │    │  (int8, 96d)        │   │
│  └──────────────┘    └──────────────┘    └──────────────────────┘   │
│         │                   │                      │                 │
│         ▼                   ▼                      ▼                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│  │  Dependency  │───▶│  Call Graph  │    │  FAISS/cuBLAS        │   │
│  │  Extractor   │    │  (per-lang)  │    │  Vector Index        │   │
│  └──────────────┘    └──────────────┘    └──────────────────────┘   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                          QUERY FLOW                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  "add rate limiting"  ──▶  FSQ Search  ──▶  Top-K Matches           │
│                                │                  │                  │
│                                ▼                  ▼                  │
│                         Dependency Graph    Expand via Call Graph    │
│                                │                  │                  │
│                                ▼                  ▼                  │
│                         Full Code Paths    Tree Output (signatures)  │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## Hierarchical Code Units

Every codebase has an implicit hierarchy. We model it as:

```
Main (root)
├── File: api/routes.py
│   ├── Class: Router
│   │   ├── Function: __init__
│   │   ├── Function: add_route
│   │   └── Function: handle_request
│   └── Function: create_app
├── File: api/middleware.py
│   └── Class: RateLimiter
│       ├── Function: __init__
│       └── Function: __call__
└── ...
```

### Rules

1. **Main** is the root - represents the entire codebase
2. **Files** are children of Main
3. **Classes** can contain:
   - Functions (methods)
   - Other classes (nested)
4. **Functions** can contain:
   - Other functions (closures/nested)
   - Classes (rare but valid in Python/JS)
5. Every entity has a **signature** (name + params for functions, name + bases for classes)

### Entity Schema

```python
@dataclass
class CodeEntity:
    id: str                     # Unique ID (hash of path + name + type)
    type: Literal["main", "file", "class", "function"]
    name: str                   # Entity name
    signature: str              # Full signature (e.g., "def foo(x, y) -> int")
    file_path: str              # Source file
    start_line: int             # Start line in file
    end_line: int               # End line in file
    parent_id: str | None       # Parent entity ID
    children_ids: list[str]     # Child entity IDs

    # For embedding
    context: str                # Signature + docstring + first few lines
    embedding: np.ndarray       # FSQ int8 embedding (96d)
```

## Dependency Graph

Beyond hierarchical containment, we track **call relationships**:

```python
@dataclass
class Dependency:
    source_id: str              # Caller entity ID
    target_id: str              # Callee entity ID
    type: Literal["calls", "imports", "inherits", "uses"]
    line: int                   # Line where dependency occurs
```

### Dependency Types

| Type | Description | Example |
|------|-------------|---------|
| `calls` | Function/method invocation | `foo()` calls `bar()` |
| `imports` | Module/symbol import | `from x import y` |
| `inherits` | Class inheritance | `class A(B)` |
| `uses` | Variable/attribute access | `obj.attr` |

## Language Support Strategy

**Phase 1: Python** (most common for ML/AI codebases)
- tree-sitter-python for AST
- Custom dependency extractor for imports, calls, inheritance

**Phase 2: JavaScript/TypeScript**
- tree-sitter-javascript, tree-sitter-typescript
- Handle ES6 imports, CommonJS requires, class syntax

**Phase 3: Go, Rust, Java**
- Add as needed

### tree-sitter Advantages

- 40+ language grammars available
- Incremental parsing (fast updates)
- Consistent AST structure across languages
- Battle-tested (used by GitHub, Neovim, etc.)

## FSQ Integration

Each code entity gets an FSQ embedding:

```python
def embed_entity(entity: CodeEntity) -> np.ndarray:
    """Generate FSQ int8 embedding for a code entity."""
    # Combine signature + docstring + context
    text = f"{entity.signature}\n{entity.context}"

    # Encode with CodeT5+ FSQ model
    embedding = model.encode(text)  # Returns int8 (96d)

    return embedding
```

### Why FSQ for Code?

| Metric | float32 (768d) | FSQ int8 (96d) | Benefit |
|--------|----------------|----------------|---------|
| Storage per entity | 3072 bytes | 96 bytes | 32x smaller |
| 1M entities | 2.9 GB | 91 MB | Fits in VRAM |
| Search (1M) | ~10ms | ~3ms | 3x faster |

## Query Pipeline

```python
def find_relevant_code(instruction: str, top_k: int = 10) -> list[CodePath]:
    """
    Given a coding instruction, find all relevant code paths.

    Returns tree of signatures showing the full dependency chain.
    """
    # 1. Embed the instruction
    query_emb = model.encode(instruction)

    # 2. Find top-k matching entities via FSQ search
    matches = index.search(query_emb, k=top_k)

    # 3. Expand each match via dependency graph
    paths = []
    for match in matches:
        # Get all callers (who calls this?)
        callers = graph.get_callers(match.id, depth=None)  # Full transitive

        # Get all callees (what does this call?)
        callees = graph.get_callees(match.id, depth=None)  # Full transitive

        paths.append(CodePath(
            entity=match,
            callers=callers,
            callees=callees
        ))

    # 4. Merge overlapping paths
    merged = merge_paths(paths)

    return merged
```

## Output Format

Tree with tabs/newlines showing hierarchy and dependencies:

```
Query: "add rate limiting to the API"

Relevant Code Paths:
────────────────────

api/routes.py
    class Router:
        def __init__(self, middleware: list)
        def handle_request(self, request: Request) -> Response
            ← called by: main.py:create_app()
            → calls: middleware.RateLimiter.__call__()
            → calls: handlers.process_request()

api/middleware.py
    class RateLimiter:
        def __init__(self, rate: int, window: int)
        def __call__(self, request: Request) -> Response
            ← called by: Router.handle_request()
            → calls: cache.Redis.get()
            → calls: cache.Redis.incr()

main.py
    def create_app() -> App
        → calls: Router.__init__()
        → calls: RateLimiter.__init__()
```

## Storage Format

### Index Files

```
codebase_index/
├── entities.json           # All code entities (metadata only)
├── embeddings.npy          # FSQ int8 embeddings (N x 96)
├── dependencies.json       # Call graph edges
├── hierarchy.json          # Parent-child relationships
└── faiss.index             # FAISS index for fast search
```

### Incremental Updates

On file change:
1. Re-parse changed file with tree-sitter
2. Update affected entities
3. Re-embed only changed entities
4. Update FAISS index (remove old, add new)

## Implementation Plan

### Phase 1: Core Infrastructure
- [ ] tree-sitter Python parsing
- [ ] Hierarchical entity extraction
- [ ] FSQ embedding generation
- [ ] Basic search (no dependencies yet)

### Phase 2: Dependency Graph
- [ ] Python import resolution
- [ ] Python call graph extraction
- [ ] Graph storage and querying
- [ ] Path expansion algorithm

### Phase 3: Query Interface
- [ ] Natural language query handling
- [ ] Tree output formatting
- [ ] Integration with LLM context

### Phase 4: Multi-Language
- [ ] JavaScript/TypeScript support
- [ ] Go support
- [ ] Language detection and routing

## References

- [tree-sitter](https://tree-sitter.github.io/tree-sitter/) - Parsing library
- [code-graph-rag](https://github.com/vitali87/code-graph-rag) - Similar project (uses Memgraph)
- [Depends](https://github.com/multilang-depends/depends) - Multi-language dependency analysis
- FSQ retrieval - Our embedding system (this repo)
