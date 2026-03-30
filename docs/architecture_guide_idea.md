# Architecture Guide Tool - Implementation Plan

## Vision
Build an MCP server that provides dependency-aware code context to LLMs, leveraging FSQ embeddings to compress and search vast amounts of code efficiently.

**Core insight:** Embeddings compress way more "understanding" than fits in an LLM context window. A 100k token context is ~400KB, but you could index millions of code snippets with int8 embeddings in the same memory.

**Key decision:** Focus on **dependency-aware context** - the richest place for squeezing more data into smaller space. When you're editing function A, you don't want "similar code" - you want "what breaks if I change this".

## Goals
1. **Dependency-aware retrieval** - Know what calls what, what imports what, what inherits from what
2. **Hierarchical understanding** - Module contains classes contains functions (nested arbitrarily)
3. **MCP interface** - Standard protocol for Claude/Copilot/any LLM to query the index
4. **Work on tiny systems** - Leverage int8 efficiency (96 bytes per embedding, fast search)

---

## Architecture

### Model 1: FSQ Encoder

**Switching from CodeT5+ to UniXcoder:**
- UniXcoder has **CLS token** (better for hierarchical summarization)
- CodeT5+ uses mean pooling (averages out structure)
- CLS learns to be a "summary" of the whole input - ideal for "what is this class about"

| Property | CodeT5+ | UniXcoder |
|----------|---------|-----------|
| Pooling | Mean | **CLS** |
| Encoder dim | 256d | 768d |
| FSQ output | 96d int8 | 96d int8 |
| Compression | 10.7x | 10.7x |

**Status:** UniXcoder support implemented, ready to train after current CodeT5+ run completes.

```bash
# Train UniXcoder with DDP (4 GPUs)
make train-unixcoder-ddp VERSION=unixcoder-0.1.0 EPOCHS=10
```

### Hierarchical Code Chunking

Each code unit gets its own embedding. Hierarchy is explicit:

```
Module ("main" - implicit class/function for top-level code)
├── function_a          → embedding + edges
├── ClassB              → embedding + edges
│   ├── method_b1       → embedding + edges
│   ├── method_b2       → embedding + edges
│   └── NestedClassC    → embedding + edges
│       └── method_c1   → embedding + edges
└── function_d          → embedding + edges
    └── nested_func_d1  → embedding + edges
```

**Key insight:** Main/module-level code is treated as both a class and a function, even in languages like Python where it's implicit. This gives consistent hierarchy.

### Graph Schema

Each node (code unit) stores:
```python
{
    "id": "repo/file.py::ClassB::method_b1",
    "embedding": int8[96],           # FSQ embedding
    "source": "def method_b1(self)...",  # Actual code
    "span": {"start": 42, "end": 67},    # Line numbers

    # Edges (stored separately or inline)
    "parent": "repo/file.py::ClassB",    # Containment
    "calls": ["repo/other.py::helper"],  # What this calls
    "called_by": [...],                   # What calls this
    "imports": ["os", "sys"],            # Module imports
    "inherits": ["BaseClass"],           # Class inheritance
}
```

### Edge Types

| Edge Type | Meaning | Use Case |
|-----------|---------|----------|
| `contains` | Parent-child in hierarchy | "What's in this class?" |
| `calls` | Function A calls function B | "What breaks if I change B's signature?" |
| `called_by` | Inverse of calls | "Who uses this function?" |
| `imports` | Module imports | "What depends on this module?" |
| `inherits` | Class inheritance | "What overrides this method?" |

---

## MCP Interface

### Resources (read-only data)
```
code://repo/file.py::ClassName::method  → Source code + metadata
graph://repo                            → Full dependency graph
```

### Tools (actions)
```python
# Find what depends on a code unit
find_dependents(target="file.py::func_a")
→ Returns: functions that call func_a, classes that use it, etc.

# Find what a code unit depends on
find_dependencies(target="file.py::ClassB")
→ Returns: imports, called functions, base classes

# Impact analysis - what breaks if I change this?
analyze_impact(target="file.py::func_a", change_type="signature")
→ Returns: all callers that would need updating

# Semantic search within dependency context
search_related(query="authentication", scope="file.py::AuthModule")
→ Returns: code related to auth within the module's dependency tree

# Get hierarchical context
get_context(target="file.py::ClassB::method", levels_up=2, levels_down=1)
→ Returns: method + its class + the module + method's nested functions
```

---

## Processing Pipeline

### Step 1: Parse & Chunk
```
OSS Repo → tree-sitter parse → Extract hierarchy
         → For each node: (id, source, parent, span)
```

**Languages:** Python, JavaScript, TypeScript, Go, Java, Rust (tree-sitter has good support)

### Step 2: Extract Dependencies
```
For each node:
  - Static analysis: imports, function calls, class inheritance
  - Store as edges in graph
```

### Step 3: Embed
```
For each node:
  - UniXcoder encode → 768d CLS embedding
  - FSQ quantize → 96d int8
  - Store in index
```

### Step 4: Index & Serve
```
- Embedding index: FAISS or custom int8 search
- Graph storage: SQLite or embedded DB
- MCP server: Expose tools + resources
```

---

## Open Questions

1. **Chunking granularity** - How small? Individual statements? Or just functions/classes?
2. **Cross-file dependencies** - How to resolve imports across the whole repo?
3. **Incremental updates** - When a file changes, how to update just affected embeddings?
4. **Graph storage** - SQLite? Custom format? Memory-mapped?

## Next Steps

1. ✅ Implement UniXcoder support (done, ready to train)
2. ⏳ Train UniXcoder FSQ model (after current training completes)
3. 🔲 Build tree-sitter chunking pipeline
4. 🔲 Implement dependency extraction
5. 🔲 Build MCP server skeleton
6. 🔲 Test on a real OSS repo

## Assets
- Trained FSQ model: `checkpoints/learnable-scale-0.2.0/` (CodeT5+)
- UniXcoder model: (training next)
- High-quality OSS corpus: (user has this)
- CodeSearchNet training data: Already used for Model 1
