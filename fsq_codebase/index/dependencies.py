"""
Lazy dependency indexing for external packages.

Indexes external dependencies (site-packages) on-demand with background loading.
Packages used in the codebase are discovered and queued for indexing.
Search misses bump packages to the top of the priority queue.
"""

import threading
import queue
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable
import numpy as np

from ..entities import CodeEntity
from ..context.package_resolver import PackageResolver, PackageInfo
from ..embedding import FSQEmbedder


@dataclass
class PackageStatus:
    """Status of a package in the dependency index."""
    name: str
    status: str  # "pending", "indexing", "indexed", "failed"
    priority: int = 0  # Higher = more urgent
    num_entities: int = 0
    error: str = ""
    requested_at: float = field(default_factory=time.time)


class DependencyIndex:
    """
    Lazy-loading index for external dependencies.

    Features:
    - Discovers dependencies from codebase imports
    - Background indexes packages with priority queue
    - Search-miss promotion (unindexed hit → top of queue)
    - Unified search across local + dependencies

    Usage:
        dep_index = DependencyIndex(embedder)
        dep_index.discover_from_codebase(source_dir)
        dep_index.start_background_indexing()

        # Search (includes pending packages info)
        results, pending = dep_index.search(query_emb, top_k=10)

        # Promote a package (e.g., user clicked on unindexed result)
        dep_index.promote_package("torch")
    """

    def __init__(
        self,
        embedder: FSQEmbedder,
        include_stdlib: bool = False,
        max_entities_per_package: int = 500,
    ):
        self.embedder = embedder
        self.resolver = PackageResolver(include_stdlib=include_stdlib)
        self.max_entities_per_package = max_entities_per_package

        # Indexed data
        self.entities: list[CodeEntity] = []
        self.embeddings: Optional[np.ndarray] = None
        self.by_package: dict[str, list[int]] = {}  # package_name -> entity indices

        # Package status tracking
        self.packages: dict[str, PackageStatus] = {}
        self._lock = threading.RLock()

        # Priority queue for background indexing
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._indexing_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Callbacks
        self._on_package_indexed: Optional[Callable[[str, int], None]] = None

    def discover_from_codebase(self, source_dir: Path | str) -> list[str]:
        """
        Discover dependencies used in a codebase.

        Scans all Python files for imports and queues discovered packages.
        Returns list of discovered package names.
        """
        source_dir = Path(source_dir)
        discovered = set()

        for py_file in source_dir.rglob("*.py"):
            try:
                imports = self.resolver.extract_imports_from_file(py_file)
                for imp in imports:
                    # Get top-level package name
                    pkg_name = imp.module.split(".")[0] if imp.module else ""
                    if pkg_name and not self._is_local_module(pkg_name, source_dir):
                        discovered.add(pkg_name)
            except Exception:
                continue

        # Queue discovered packages
        for pkg_name in discovered:
            self._queue_package(pkg_name, priority=1)

        return sorted(discovered)

    def _is_local_module(self, module_name: str, source_dir: Path) -> bool:
        """Check if a module is part of the local codebase."""
        # Check if there's a matching .py file or package directory
        if (source_dir / f"{module_name}.py").exists():
            return True
        if (source_dir / module_name / "__init__.py").exists():
            return True
        return False

    def _queue_package(self, package_name: str, priority: int = 0):
        """Add package to indexing queue."""
        with self._lock:
            if package_name in self.packages:
                # Already known - maybe bump priority
                status = self.packages[package_name]
                if status.status == "pending" and priority > status.priority:
                    status.priority = priority
                    # Re-queue with new priority (negative for min-heap behavior)
                    self._queue.put((-priority, time.time(), package_name))
                return

            # New package
            self.packages[package_name] = PackageStatus(
                name=package_name,
                status="pending",
                priority=priority,
            )
            self._queue.put((-priority, time.time(), package_name))

    def promote_package(self, package_name: str):
        """
        Promote a package to highest priority (e.g., after search miss).

        Call this when user interacts with an unindexed dependency.
        """
        self._queue_package(package_name, priority=100)

    def start_background_indexing(self):
        """Start background thread for indexing packages."""
        if self._indexing_thread is not None:
            return

        self._stop_event.clear()
        self._indexing_thread = threading.Thread(
            target=self._background_indexer,
            daemon=True,
            name="DependencyIndexer",
        )
        self._indexing_thread.start()

    def stop_background_indexing(self):
        """Stop background indexing thread."""
        self._stop_event.set()
        if self._indexing_thread:
            self._indexing_thread.join(timeout=5.0)
            self._indexing_thread = None

    def _background_indexer(self):
        """Background thread that indexes packages from the queue."""
        while not self._stop_event.is_set():
            try:
                # Get next package (with timeout for stop check)
                try:
                    _, _, package_name = self._queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                # Check if already indexed
                with self._lock:
                    status = self.packages.get(package_name)
                    if not status or status.status != "pending":
                        continue
                    status.status = "indexing"

                # Index the package
                try:
                    num_entities = self._index_package(package_name)
                    with self._lock:
                        self.packages[package_name].status = "indexed"
                        self.packages[package_name].num_entities = num_entities

                    if self._on_package_indexed:
                        self._on_package_indexed(package_name, num_entities)

                except Exception as e:
                    with self._lock:
                        self.packages[package_name].status = "failed"
                        self.packages[package_name].error = str(e)

            except Exception:
                # Don't crash the background thread
                continue

    def _index_package(self, package_name: str) -> int:
        """
        Index a single package.

        Returns number of entities indexed.
        """
        # Resolve the package
        info = self.resolver.resolve(package_name)
        if not info:
            return 0

        # Get entities (limited to avoid huge packages)
        entities = info.entities[:self.max_entities_per_package]
        if not entities:
            return 0

        # Mark as external and add purl
        for entity in entities:
            entity.qualified_name = f"pkg:{package_name}/{entity.qualified_name}"

        # Generate embeddings
        texts = [e.embedding_text() for e in entities]
        new_embeddings = self.embedder.encode(texts)

        # Add to index
        with self._lock:
            start_idx = len(self.entities)
            self.entities.extend(entities)

            if self.embeddings is None:
                self.embeddings = new_embeddings
            else:
                self.embeddings = np.vstack([self.embeddings, new_embeddings])

            # Track by package
            self.by_package[package_name] = list(range(start_idx, start_idx + len(entities)))

        return len(entities)

    def index_package_sync(self, package_name: str) -> int:
        """
        Index a package synchronously (blocking).

        Use for immediate needs (e.g., user explicitly requests).
        """
        with self._lock:
            status = self.packages.get(package_name)
            if status and status.status == "indexed":
                return status.num_entities

        self._queue_package(package_name, priority=0)
        with self._lock:
            self.packages[package_name].status = "indexing"

        try:
            num_entities = self._index_package(package_name)
            with self._lock:
                self.packages[package_name].status = "indexed"
                self.packages[package_name].num_entities = num_entities
            return num_entities
        except Exception as e:
            with self._lock:
                self.packages[package_name].status = "failed"
                self.packages[package_name].error = str(e)
            return 0

    def search(
        self,
        query_emb: np.ndarray,
        top_k: int = 10,
    ) -> tuple[list[tuple[int, float]], list[str]]:
        """
        Search indexed dependencies.

        Returns:
            - List of (entity_index, score) tuples
            - List of pending package names (not yet indexed)
        """
        with self._lock:
            pending = [
                name for name, status in self.packages.items()
                if status.status == "pending"
            ]

            if self.embeddings is None or len(self.embeddings) == 0:
                return [], pending

            # Compute similarities
            # query_emb is int8, embeddings are int8
            # Use float32 for dot product
            query_f = query_emb.astype(np.float32).flatten()
            emb_f = self.embeddings.astype(np.float32)

            # Normalize
            query_norm = query_f / (np.linalg.norm(query_f) + 1e-8)
            emb_norms = np.linalg.norm(emb_f, axis=1, keepdims=True) + 1e-8
            emb_normalized = emb_f / emb_norms

            # Cosine similarity
            scores = emb_normalized @ query_norm

            # Top-k
            top_indices = np.argsort(scores)[::-1][:top_k]
            results = [(int(idx), float(scores[idx])) for idx in top_indices]

            return results, pending

    def get_entity(self, index: int) -> Optional[CodeEntity]:
        """Get entity by index."""
        with self._lock:
            if 0 <= index < len(self.entities):
                return self.entities[index]
        return None

    def get_package_status(self, package_name: str) -> Optional[PackageStatus]:
        """Get status of a package."""
        with self._lock:
            return self.packages.get(package_name)

    def get_all_status(self) -> dict[str, PackageStatus]:
        """Get status of all packages."""
        with self._lock:
            return dict(self.packages)

    def stats(self) -> dict:
        """Get dependency index statistics."""
        with self._lock:
            status_counts = {"pending": 0, "indexing": 0, "indexed": 0, "failed": 0}
            for status in self.packages.values():
                status_counts[status.status] = status_counts.get(status.status, 0) + 1

            return {
                "num_packages": len(self.packages),
                "num_entities": len(self.entities),
                "status_counts": status_counts,
                "embedding_bytes": self.embeddings.nbytes if self.embeddings is not None else 0,
            }

    def on_package_indexed(self, callback: Callable[[str, int], None]):
        """Set callback for when a package is indexed."""
        self._on_package_indexed = callback
