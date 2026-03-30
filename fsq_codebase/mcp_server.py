"""
MCP (Model Context Protocol) server for code context extraction.

Exposes code context extraction as an MCP tool for LLM integrations.

Usage:
    python -m fsq_codebase.mcp_server --index /path/to/index
"""

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Set

# MCP protocol types
MCP_VERSION = "2024-11-05"

# File extensions to watch for changes
WATCHED_EXTENSIONS = {'.py', '.js', '.ts', '.tsx', '.jsx', '.java', '.go', '.rs', '.rb', '.php', '.c', '.cpp', '.h', '.hpp', '.cs'}

# Feedback data directory (next to the index)
FEEDBACK_DIR = Path(__file__).parent.parent / "data" / "feedback"


class FeedbackLogger:
    """
    Log search queries and selections for training data.

    Saves to: data/feedback/
        - searches.jsonl: All search queries with results
        - selections.jsonl: Which entities user selected
        - pairs.jsonl: (query, selected_entity) pairs ready for training
        - _state.json: Persists last query across process invocations
    """

    def __init__(self, feedback_dir: Optional[Path] = None):
        self.feedback_dir = Path(feedback_dir) if feedback_dir else FEEDBACK_DIR
        self.feedback_dir.mkdir(parents=True, exist_ok=True)

        self.searches_path = self.feedback_dir / "searches.jsonl"
        self.selections_path = self.feedback_dir / "selections.jsonl"
        self.pairs_path = self.feedback_dir / "pairs.jsonl"
        self._state_path = self.feedback_dir / "_state.json"

        # Load persisted state (survives across process invocations)
        self._last_query: Optional[str] = None
        self._last_results: Optional[list] = None
        self._load_state()

    def _load_state(self):
        """Load last query/results from disk."""
        try:
            if self._state_path.exists():
                with open(self._state_path) as f:
                    state = json.load(f)
                    self._last_query = state.get("query")
                    self._last_results = state.get("results")
        except Exception:
            pass

    def _save_state(self):
        """Persist last query/results to disk."""
        try:
            with open(self._state_path, "w") as f:
                json.dump({
                    "query": self._last_query,
                    "results": self._last_results,
                    "timestamp": datetime.now().isoformat(),
                }, f)
        except Exception:
            pass

    def log_search(self, query: str, results: list):
        """Log a search query and its results."""
        self._last_query = query
        self._last_results = results
        self._save_state()

        entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "results": [
                {"id": r["id"], "name": r["qualified_name"], "score": r["score"]}
                for r in results
            ],
        }
        self._append(self.searches_path, entry)

    def log_selection(self, entity_id: str, entity_name: str, query: Optional[str] = None):
        """Log user selection of an entity."""
        # Use provided query, or fall back to persisted last query
        query = query or self._last_query

        # Find rank in last results if available
        rank = None
        if self._last_results:
            for i, r in enumerate(self._last_results):
                if r["id"] == entity_id:
                    rank = i
                    break

        # Log selection with full context
        selection_entry = {
            "timestamp": datetime.now().isoformat(),
            "entity_id": entity_id,
            "entity_name": entity_name,
            "query": query,
            "rank": rank,
            "was_in_results": rank is not None,
        }
        self._append(self.selections_path, selection_entry)

        # Log training pair (query → positive entity)
        # This is the key training data: "for this query, user chose this entity"
        if query:
            pair_entry = {
                "query": query,
                "positive_id": entity_id,
                "positive_name": entity_name,
                "rank": rank,
                "timestamp": datetime.now().isoformat(),
            }
            self._append(self.pairs_path, pair_entry)

    def _append(self, path: Path, entry: dict):
        """Append entry to log file."""
        try:
            with open(path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass  # Don't fail on logging errors


class FileWatcher:
    """Watch for file changes and trigger reindexing."""

    def __init__(self, source_dir: str, callback, debounce_seconds: float = 2.0):
        self.source_dir = Path(source_dir).resolve()
        self.callback = callback
        self.debounce_seconds = debounce_seconds
        self.pending_files: Set[str] = set()
        self.lock = threading.Lock()
        self.timer: Optional[threading.Timer] = None
        self.observer = None

    def start(self):
        """Start watching for file changes."""
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler

            class Handler(FileSystemEventHandler):
                def __init__(handler_self, watcher):
                    handler_self.watcher = watcher

                def on_modified(handler_self, event):
                    if not event.is_directory:
                        handler_self.watcher._on_file_change(event.src_path)

                def on_created(handler_self, event):
                    if not event.is_directory:
                        handler_self.watcher._on_file_change(event.src_path)

            self.observer = Observer()
            self.observer.schedule(Handler(self), str(self.source_dir), recursive=True)
            self.observer.start()
            print(f"File watcher started for {self.source_dir}", file=sys.stderr)

        except ImportError:
            print("watchdog not installed, file watching disabled", file=sys.stderr)

    def stop(self):
        """Stop watching."""
        if self.observer:
            self.observer.stop()
            self.observer.join()

    def _on_file_change(self, file_path: str):
        """Handle a file change event."""
        path = Path(file_path)

        # Skip non-code files
        if path.suffix not in WATCHED_EXTENSIONS:
            return

        # Skip common non-code directories
        if any(p in path.parts for p in ['.git', '__pycache__', 'venv', 'node_modules', '.venv']):
            return

        with self.lock:
            self.pending_files.add(str(path))

            # Debounce - reset timer
            if self.timer:
                self.timer.cancel()
            self.timer = threading.Timer(self.debounce_seconds, self._flush)
            self.timer.start()

    def _flush(self):
        """Flush pending changes to callback."""
        with self.lock:
            if self.pending_files:
                files = list(self.pending_files)
                self.pending_files.clear()
                # Call callback in separate thread to not block
                threading.Thread(target=self.callback, args=(files,), daemon=True).start()


class MCPServer:
    """Simple MCP server for code context extraction."""

    INDEX_FILENAME = ".codebase.index"  # Hidden file, no gitignore needed

    def __init__(self, index_path: Optional[str] = None, feedback_dir: Optional[str] = None, verbose: bool = False, device: str = "auto"):
        self.index = None
        self.extractor = None
        self.index_path = index_path
        self.verbose = verbose
        self.device = device
        self.feedback = FeedbackLogger(feedback_dir)
        self.file_watcher: Optional[FileWatcher] = None
        self._reindex_lock = threading.Lock()
        self._project_dir: Optional[Path] = None  # Set from MCP roots

        # Bidirectional MCP: track outgoing requests
        self._next_request_id = 1
        self._pending_requests: dict = {}  # id -> callback
        self._roots_requested = False
        self._indexing_started = False

    def _log(self, message: str):
        """Log message to stderr if verbose mode is enabled."""
        if self.verbose:
            print(f"[fsq] {message}", file=sys.stderr, flush=True)

    def _send_request(self, method: str, params: Optional[dict] = None) -> int:
        """Send a JSON-RPC request to the client (bidirectional MCP)."""
        req_id = self._next_request_id
        self._next_request_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params:
            request["params"] = params
        print(json.dumps(request), flush=True)
        self._log(f"Sent request: {method} (id={req_id})")
        return req_id

    def _request_roots(self):
        """Request project roots from the client via roots/list."""
        if self._roots_requested:
            return
        self._roots_requested = True

        # If we already got roots from initialize, skip roots/list and start indexing
        if self._project_dir is not None:
            self._log(f"Using roots from initialize: {self._project_dir}")
            self._maybe_start_indexing()
            return

        # Request roots from client (bidirectional MCP)
        req_id = self._send_request("roots/list")
        self._pending_requests[req_id] = self._handle_roots_response

        # Timeout: if client doesn't respond in 3 seconds, fall back to PWD
        def roots_timeout():
            if req_id in self._pending_requests:
                self._log("roots/list timeout, falling back to PWD")
                self._pending_requests.pop(req_id, None)
                self._maybe_start_indexing()

        timer = threading.Timer(3.0, roots_timeout)
        timer.daemon = True
        timer.start()

    def _handle_roots_response(self, result: dict):
        """Handle roots/list response from client."""
        roots = result.get("roots", [])
        self._log(f"Received roots: {roots}")

        if roots and isinstance(roots, list):
            for root in roots:
                if isinstance(root, dict) and "uri" in root:
                    uri = root["uri"]
                    if uri.startswith("file://"):
                        path = Path(uri[7:])  # Strip file://
                        if path.is_dir():
                            self._project_dir = path
                            self._log(f"Project root from roots/list: {path}")
                            break

        # Now start indexing (whether we got roots or not)
        self._maybe_start_indexing()

    def _handle_roots_error(self, error: dict):
        """Handle roots/list error (client doesn't support roots)."""
        self._log(f"roots/list not supported: {error.get('message', 'unknown')}")
        # Fall back to PWD-based indexing
        self._maybe_start_indexing()

    def _maybe_start_indexing(self):
        """Start indexing if we have a project dir and no index yet."""
        if self._indexing_started:
            return  # Prevent double-indexing from timeout + response race
        if self.index is not None or self.index_path:
            return  # Already loaded or explicit path provided

        try:
            project_dir = self._get_project_dir()
            self._indexing_started = True
            self._log(f"Starting index for: {project_dir}")
            self._do_startup_index()
        except RuntimeError as e:
            self._log(f"Cannot index: {e}")

    def _looks_like_project(self, path: Path) -> bool:
        """Check if a directory looks like a project root (has common project markers)."""
        markers = [
            ".git", "package.json", "pyproject.toml", "Cargo.toml", "go.mod",
            "pom.xml", "build.gradle", "Makefile", "CMakeLists.txt", ".gitignore",
            "requirements.txt", "setup.py", "composer.json", "Gemfile",
        ]
        for marker in markers:
            if (path / marker).exists():
                return True
        return False

    def _get_project_dir(self) -> Path:
        """Get project directory (set from MCP roots in initialize, fallback to PWD)."""
        if self._project_dir is None:
            # Fallback to PWD environment variable
            pwd = os.environ.get("PWD", os.getcwd())
            path = Path(pwd).resolve()

            # Safety check for `/` or home - but allow if it looks like a sandboxed project
            if path == Path("/") or path == Path.home():
                if self._looks_like_project(path):
                    # Sandbox case: `/` contains project files, so it's safe to index
                    self._log(f"Path {path} looks like sandboxed project root, allowing")
                else:
                    raise RuntimeError(f"Refusing to index {path} - no project markers found. MCP client must send roots.")
            self._project_dir = path
            self._log(f"Fallback to PWD: {path}")
        return self._project_dir

    def _do_startup_index(self):
        """Create index on startup."""
        project_dir = self._get_project_dir()
        index_path = project_dir / self.INDEX_FILENAME
        self._log(f"Indexing {project_dir}")

        # Capture stdout during indexing to prevent pollution of MCP protocol
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            result = self.load_index(str(index_path), source_dir=str(project_dir))
        finally:
            captured = sys.stdout.getvalue()
            sys.stdout = old_stdout
            if captured and self.verbose:
                for line in captured.strip().split('\n'):
                    if line:
                        print(f"[index] {line}", file=sys.stderr)

        if "error" in result:
            self._log(f"Index error: {result['error']}")
            return
        # Start file watcher
        self.file_watcher = FileWatcher(str(project_dir), self.reindex_files)
        self.file_watcher.start()

    def _ensure_index(self) -> Optional[str]:
        """Ensure index is loaded, auto-creating from project dir if needed. Returns error string or None."""
        if self.index is not None:
            return None

        project_dir = self._get_project_dir()

        # Auto-create index from project directory
        index_path = project_dir / self.INDEX_FILENAME
        self._log(f"Auto-creating index from {project_dir}")

        # Capture stdout during indexing
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            result = self.load_index(str(index_path), source_dir=str(project_dir))
        finally:
            captured = sys.stdout.getvalue()
            sys.stdout = old_stdout
            if captured and self.verbose:
                for line in captured.strip().split('\n'):
                    if line:
                        print(f"[index] {line}", file=sys.stderr)

        if "error" in result:
            return result["error"]

        # Start file watcher
        self.file_watcher = FileWatcher(str(project_dir), self.reindex_files)
        self.file_watcher.start()
        return None

    def load_index(self, index_path: str, source_dir: str = ".") -> dict:
        """Load a codebase index, creating it if it doesn't exist."""
        from . import CodebaseIndex
        from .context import ContextExtractor
        import sys

        path = Path(index_path)

        # Auto-create index if missing
        if not path.exists():
            self._log(f"Creating index from {source_dir}/ ...")
            try:
                # Create index from source directory
                index = CodebaseIndex.create(
                    source_dir=source_dir,
                    device=self.device,
                    show_progress=self.verbose,
                )
                index.save(str(path))
                self._log(f"Index saved to {path}")

            except Exception as e:
                return {"error": f"Failed to create index: {e}"}

        self.index = CodebaseIndex.load(path, device=self.device)
        self.extractor = ContextExtractor(
            entities=self.index.entities,
            callers=self.index.callers,
            callees=self.index.callees,
            source_dir=self.index.metadata.get("source_dir", "."),
            include_externals=True,
        )
        self.index_path = str(path)

        # Warmup query to load the encoder model
        self._log("Loading encoder model...")
        _ = self.index.query("warmup", top_k=1)
        self._log("Encoder loaded, ready for queries")

        return {
            "status": "loaded",
            "num_entities": len(self.index),
        }

    def reindex_files(self, files: list) -> dict:
        """Incrementally reindex changed files."""
        if self.index is None:
            return {"error": "No index loaded"}

        with self._reindex_lock:
            updated = 0
            added = 0
            errors = []

            for file_path in files:
                try:
                    path = Path(file_path)
                    if not path.exists():
                        # File was deleted - remove from index
                        self.index.remove_file(str(path))
                        continue

                    # Check if file already in index
                    existing = self.index.get_entities_in_file(str(path))
                    if existing:
                        self.index.remove_file(str(path))
                        updated += 1
                    else:
                        added += 1

                    # Re-index the file
                    self.index.index_file(str(path))

                except Exception as e:
                    errors.append({"file": file_path, "error": str(e)})

            # Recompute embeddings for new/updated entities
            if updated > 0 or added > 0:
                try:
                    self.index.compute_embeddings()
                    self.index.save()
                    self._log(f"Reindexed {updated} updated, {added} new files")
                except Exception as e:
                    errors.append({"error": f"Failed to compute embeddings: {e}"})

            return {
                "updated": updated,
                "added": added,
                "errors": errors,
            }

    def search(self, query: str, top_k: int = 10) -> list:
        """Search the codebase."""
        error = self._ensure_index()
        if error:
            return []

        results = self.index.query(query, top_k=top_k)
        result_list = [
            {
                "id": r.entity.id,
                "name": r.entity.name,
                "qualified_name": r.entity.qualified_name,
                "file_path": r.entity.file_path,
                "line": r.entity.start_line,
                "score": r.score,
            }
            for r in results.results
        ]

        # Log search for training
        self.feedback.log_search(query, result_list)

        return result_list

    def extract_context(
        self,
        entity_id: str,
        query: Optional[str] = None,
        include_externals: bool = False,
        signatures_only: bool = True,
        max_depth: Optional[int] = None,
    ) -> str:
        """
        Extract code context for LLM consumption.

        Args:
            entity_id: Entity ID from search_code results (REQUIRED)
            query: Original search query (for logging only)
            include_externals: Include external package dependencies
            signatures_only: Return only signatures (default True for minimal tokens)
            max_depth: Maximum call graph depth

        Returns:
            Repomix-style formatted context
        """
        if not entity_id:
            return "Error: entity_id is required. Use search_code first, then AskUserQuestion to let user pick."

        error = self._ensure_index()
        if error:
            return f"Error: {error}"

        target_id = entity_id

        try:
            from .context import RepomixFormatter

            graph = self.extractor.extract(target_id, max_depth=max_depth)

            # Log selection for training
            self.feedback.log_selection(
                entity_id=target_id,
                entity_name=graph.target.entity.qualified_name,
                query=query,
            )

            # Filter externals if not requested
            if not include_externals:
                graph.externals = []

            formatter = RepomixFormatter()
            if signatures_only:
                return formatter.format_signatures(graph)
            return formatter.format(graph)

        except Exception as e:
            return f"Error: {e}"

    def codeinfuse(
        self,
        query: str,
        selection: int = 0,
        top_k: int = 10,
        signatures_only: bool = True,
        include_externals: bool = False,
    ) -> str:
        """
        Interactive code context injection.

        - selection=0 (default): Returns numbered list of top matches for user to pick
        - selection=1-N: Returns full context for that result

        The selection is logged for training data.
        """
        error = self._ensure_index()
        if error:
            return f"Error: {error}"

        # Search for relevant entities
        results = self.search(query, top_k=top_k)
        if not results:
            return f"No results found for: {query}"

        # If user made a selection, return the context directly
        if selection > 0:
            if selection > len(results):
                return f"Error: Selection {selection} out of range (1-{len(results)})"

            selected = results[selection - 1]
            return self.extract_context(
                entity_id=selected["id"],
                query=query,
                signatures_only=signatures_only,
                include_externals=include_externals,
            )

        # No selection yet - return numbered list for user to pick
        lines = []
        lines.append(f"## Search Results for: {query}")
        lines.append("")
        lines.append("Pick a number to get full context:")
        lines.append("")
        lines.append("**0.** Skip - don't provide context")
        lines.append("")

        for i, r in enumerate(results, 1):
            score_pct = r["score"] * 100
            lines.append(f"**{i}.** `{r['qualified_name']}`")
            lines.append(f"   {r['file_path']}:{r['line']} | score: {score_pct:.1f}%")
            lines.append(f"   entity_id: `{r['id']}`")
            lines.append("")

        lines.append("---")
        lines.append("**STOP: You MUST now call AskUserQuestion to let the user pick a number.**")
        lines.append("Do NOT pick for them. Do NOT skip this step. Call AskUserQuestion immediately.")

        return "\n".join(lines)

    def get_tools(self) -> list:
        """Return MCP tool definitions."""
        return [
            {
                "name": "codeinfuse",
                "description": (
                    "INTERACTIVE code context search. "
                    "First call (selection=0): Returns numbered list of matches. "
                    "CRITICAL: After first call, you MUST IMMEDIATELY call AskUserQuestion to let user pick a number - DO NOT skip this step or pick for them. "
                    "Second call (selection=N): Returns full context for selection N. "
                    "User selections are logged for training data."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language description of what you want to do",
                        },
                        "selection": {
                            "type": "integer",
                            "description": "User's selection (1-N). If 0 or omitted, shows search results list.",
                            "default": 0,
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of results to show (default 10)",
                            "default": 10,
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "search_code",
                "description": (
                    "Search codebase for relevant functions/classes. Returns top matches with IDs. "
                    "ALWAYS use this first to find candidates, then use AskUserQuestion to let user pick. "
                    "After user selects, use extract_code_context with the entity_id."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural language search query",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of results (default 10)",
                            "default": 10,
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "extract_code_context",
                "description": (
                    "Get code context for a specific entity (from search_code results). "
                    "Returns signatures of function/class with callers and callees. "
                    "Use entity_id from search_code results for precise targeting."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "entity_id": {
                            "type": "string",
                            "description": "Entity ID from search_code results (REQUIRED)",
                        },
                        "signatures_only": {
                            "type": "boolean",
                            "description": "Return only signatures (default True, set False for full code)",
                            "default": True,
                        },
                        "include_externals": {
                            "type": "boolean",
                            "description": "Include external package dependencies",
                            "default": False,
                        },
                    },
                    "required": ["entity_id"],
                },
            },
        ]

    def handle_request(self, request: dict) -> Optional[dict]:
        """Handle an MCP request. Returns None for notifications (no response needed)."""
        method = request.get("method")
        params = request.get("params", {})
        req_id = request.get("id")

        # Notifications don't have an id and don't get responses
        if req_id is None:
            if method == "notifications/initialized":
                self._log("Client initialized, requesting roots...")
                # Request roots from client (bidirectional MCP)
                self._request_roots()
            return None

        if method == "initialize":
            # Debug: log what we received
            self._log(f"Initialize params: {list(params.keys())}")

            # Extract project root from MCP roots if provided in initialize
            # (Some clients send roots here, others require roots/list request)
            roots = params.get("roots", [])
            if roots and isinstance(roots, list) and len(roots) > 0:
                root = roots[0]
                if isinstance(root, dict) and "uri" in root:
                    uri = root["uri"]
                    # Handle file:// URIs
                    if uri.startswith("file://"):
                        path = Path(uri[7:])  # Strip file://
                        if path.is_dir():
                            self._project_dir = path
                            self._log(f"Project root from initialize: {path}")

            # Don't auto-index yet - wait for notifications/initialized
            # then request roots via roots/list for full MCP compliance

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_VERSION,
                    "capabilities": {
                        "tools": {},
                    },
                    "serverInfo": {
                        "name": "fsq-codebase",
                        "version": "1.0.0",
                    },
                },
            }

        elif method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": self.get_tools(),
                },
            }

        elif method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})

            if tool_name == "codeinfuse":
                result = self.codeinfuse(**arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": result}],
                    },
                }

            elif tool_name == "extract_code_context":
                result = self.extract_context(**arguments)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": result}],
                    },
                }

            elif tool_name == "search_code":
                results = self.search(**arguments)
                result_text = json.dumps(results, indent=2)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": result_text}],
                    },
                }

            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Unknown tool: {tool_name}",
                    },
                }

        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": f"Unknown method: {method}",
                },
            }

    def run(self):
        """Run the MCP server (stdin/stdout)."""
        # If explicit index path provided, load it immediately
        if self.index_path:
            # Capture stdout during loading
            import io
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()
            try:
                result = self.load_index(self.index_path)
            finally:
                captured = sys.stdout.getvalue()
                sys.stdout = old_stdout
                if captured and self.verbose:
                    for line in captured.strip().split('\n'):
                        if line:
                            print(f"[index] {line}", file=sys.stderr)

            if "error" in result:
                print(json.dumps({"error": result["error"]}), file=sys.stderr)
                sys.exit(1)
            source_dir = self.index.metadata.get("source_dir", ".")
            self.file_watcher = FileWatcher(source_dir, self.reindex_files)
            self.file_watcher.start()
        # Otherwise, index will be created after MCP handshake (in notifications/initialized)
        # This allows us to get the project directory from MCP roots

        # Main loop - handles bidirectional MCP (requests and responses)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue

            try:
                message = json.loads(line)

                # Check if this is a response to one of our requests (bidirectional MCP)
                msg_id = message.get("id")
                if msg_id is not None and msg_id in self._pending_requests:
                    callback = self._pending_requests.pop(msg_id)
                    if "error" in message:
                        # Error response
                        self._handle_roots_error(message["error"])
                    else:
                        # Success response
                        callback(message.get("result", {}))
                    continue

                # Otherwise, handle as incoming request/notification
                response = self.handle_request(message)
                # Only send response for requests (not notifications)
                if response is not None:
                    print(json.dumps(response), flush=True)
            except json.JSONDecodeError as e:
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "error": {"code": -32700, "message": f"Parse error: {e}"},
                }), flush=True)
            except Exception as e:
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "error": {"code": -32603, "message": str(e)},
                }), flush=True)


    def run_http(self, host: str = "127.0.0.1", port: int = 3000):
        """Run the MCP server over HTTP with SSE."""
        from http.server import HTTPServer, BaseHTTPRequestHandler
        import urllib.parse

        server = self

        class MCPHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                if server.verbose:
                    print(f"[http] {format % args}", file=sys.stderr)

            def do_GET(self):
                if self.path == "/sse":
                    # SSE endpoint for server-to-client
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    # Keep connection open for SSE (MCP uses this for server push)
                    # For now, just send a ping and close
                    self.wfile.write(b"event: ping\ndata: {}\n\n")
                    self.wfile.flush()
                elif self.path == "/health":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "ok"}).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == "/message":
                    content_length = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(content_length).decode()

                    try:
                        request = json.loads(body)
                        response = server.handle_request(request)

                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()

                        if response is not None:
                            self.wfile.write(json.dumps(response).encode())
                        else:
                            self.wfile.write(b"{}")

                    except json.JSONDecodeError as e:
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({
                            "jsonrpc": "2.0",
                            "error": {"code": -32700, "message": f"Parse error: {e}"},
                        }).encode())
                    except Exception as e:
                        self.send_response(500)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({
                            "jsonrpc": "2.0",
                            "error": {"code": -32603, "message": str(e)},
                        }).encode())
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_OPTIONS(self):
                # CORS preflight
                self.send_response(200)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.end_headers()

        # Load index on startup for HTTP mode (no MCP handshake needed)
        if self.index_path:
            result = self.load_index(self.index_path)
            if "error" in result:
                print(f"Error loading index: {result['error']}", file=sys.stderr)
                sys.exit(1)
        else:
            # For HTTP mode, index immediately using project dir
            self._do_startup_index()

        httpd = HTTPServer((host, port), MCPHandler)
        print(f"MCP HTTP server running on http://{host}:{port}", file=sys.stderr)
        print(f"  POST /message - send MCP requests", file=sys.stderr)
        print(f"  GET /health - health check", file=sys.stderr)
        httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="FSQ Codebase MCP Server")
    parser.add_argument("--index", "-i", help="Index file to load")
    parser.add_argument("--http", action="store_true", help="Run as HTTP server instead of stdio")
    parser.add_argument("--port", "-p", type=int, default=3000, help="HTTP port (default: 3000)")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (default: 127.0.0.1)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show indexing progress notifications")
    parser.add_argument("--device", "-d", default="auto",
                        choices=["auto", "cuda", "mps", "cpu"],
                        help="Device for embeddings (default: auto)")
    args = parser.parse_args()

    server = MCPServer(index_path=args.index, verbose=args.verbose, device=args.device)
    if args.http:
        server.run_http(host=args.host, port=args.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
