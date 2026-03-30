"""
Core CodebaseIndex class.

Main API for indexing and querying codebases.
"""

import gzip
import json
import pickle
import sys
from pathlib import Path
from typing import Optional
import numpy as np

from ..entities import CodeEntity, QueryResult, QueryResults
from ..parser import EntityExtractor
from ..graph import CallGraphBuilder, expand_context
from ..embedding import FSQEmbedder
from .search import SemanticSearch


class CodebaseIndex:
    """
    Codebase index with FSQ embeddings and call graph.

    Usage:
        # Create index
        index = CodebaseIndex.create("/path/to/repo")
        index.save("repo.index")

        # Load and query
        index = CodebaseIndex.load("repo.index")
        results = index.query("add rate limiting", top_k=10)
        print(results.tree())
    """

    def __init__(
        self,
        entities: list[CodeEntity],
        embeddings: np.ndarray,
        callers: dict[str, list[str]],
        callees: dict[str, list[str]],
        metadata: Optional[dict] = None,
        device: str = "cpu",
    ):
        """
        Initialize index (usually use create() or load() instead).

        Args:
            entities: List of code entities
            embeddings: int8 embeddings [n_entities, dim]
            callers: Dict of entity_id -> caller entity_ids
            callees: Dict of entity_id -> callee entity_ids
            metadata: Optional metadata dict
        """
        self.entities = entities
        self.embeddings = embeddings
        self.callers = callers
        self.callees = callees
        self.metadata = metadata or {}

        # Build lookup indices
        self.by_id: dict[str, int] = {e.id: i for i, e in enumerate(entities)}
        self.by_name: dict[str, list[int]] = {}
        self.by_file: dict[str, list[int]] = {}

        for i, entity in enumerate(entities):
            # By qualified name
            if entity.qualified_name not in self.by_name:
                self.by_name[entity.qualified_name] = []
            self.by_name[entity.qualified_name].append(i)

            # By file
            if entity.file_path not in self.by_file:
                self.by_file[entity.file_path] = []
            self.by_file[entity.file_path].append(i)

        # Initialize search with specified device
        self._device = device
        self._search = SemanticSearch(embeddings, entities, device=self._device)
        self._embedder: Optional[FSQEmbedder] = None

    @classmethod
    def create(
        cls,
        source_dir: str | Path,
        checkpoint_path: Optional[str | Path] = None,
        exclude_dirs: Optional[set[str]] = None,
        show_progress: bool = True,
        device: str = "auto",
    ) -> "CodebaseIndex":
        """
        Create index from source directory.

        Args:
            source_dir: Path to source code directory
            checkpoint_path: Path to FSQ model checkpoint (uses default if None)
            exclude_dirs: Directories to exclude
            show_progress: Show progress during indexing
            device: Device to use ("auto", "cuda", "rocm", "mps", "cpu")

        Returns:
            CodebaseIndex instance
        """
        source_dir = Path(source_dir).resolve()

        if show_progress:
            print(f"Indexing {source_dir}...")

        # Extract entities
        if show_progress:
            print("  Extracting entities...")
        extractor = EntityExtractor()
        entities = extractor.extract_directory(source_dir, exclude_dirs)

        if show_progress:
            print(f"  Found {len(entities)} entities")

        if not entities:
            return cls([], np.array([], dtype=np.int8).reshape(0, 96), {}, {})

        # Build call graph
        if show_progress:
            print("  Building call graph...")
        graph_builder = CallGraphBuilder(entities)
        callers, callees = graph_builder.build(source_dir)

        # Generate embeddings
        if show_progress:
            print("  Generating embeddings...")

        # Get embedder - use bundled weights by default
        if checkpoint_path is None:
            # Use bundled weights from package
            embedder = FSQEmbedder.from_bundled("codet5plus-96d", device=device)
        else:
            embedder = FSQEmbedder(checkpoint_path, device=device)

        # Get texts for embedding
        texts = [e.embedding_text() for e in entities]
        embeddings = embedder.encode(texts, show_progress=show_progress)

        if show_progress:
            print(f"  Embeddings shape: {embeddings.shape}")

        metadata = {
            "source_dir": str(source_dir),
            "num_entities": len(entities),
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "bundled_model": "codet5plus-96d" if checkpoint_path is None else None,
        }

        index = cls(entities, embeddings, callers, callees, metadata)
        index._embedder = embedder

        return index

    def query(
        self,
        query_text: str,
        top_k: int = 10,
        expand_depth: int = 1,
        filter_types: Optional[list[str]] = None,
    ) -> QueryResults:
        """
        Query the index with natural language.

        Args:
            query_text: Natural language query
            top_k: Number of results to return
            expand_depth: How many levels to expand call graph
            filter_types: Only return entities of these types

        Returns:
            QueryResults with matched entities and call context
        """
        if not filter_types:
            # Default to functions/methods
            filter_types = ["function", "method"]

        # Encode query
        if self._embedder is None:
            # Try to reload embedder from metadata
            if self.metadata.get("bundled_model"):
                self._embedder = FSQEmbedder.from_bundled(
                    self.metadata["bundled_model"], device=self._device
                )
            elif self.metadata.get("checkpoint"):
                self._embedder = FSQEmbedder(self.metadata["checkpoint"], device=self._device)
            else:
                # Default to bundled model
                self._embedder = FSQEmbedder.from_bundled("codet5plus-96d", device=self._device)

        query_emb = self._embedder.encode(query_text)

        # Search
        search_results = self._search.search(query_emb, top_k=top_k, filter_types=filter_types)

        # Build results with call context
        results = []
        for idx, score in search_results:
            entity = self.entities[idx]

            # Expand context via call graph
            entity_callers, entity_callees = expand_context(
                [entity.id], self.callers, self.callees, depth=expand_depth
            )

            # Convert IDs to qualified names for display
            caller_names = []
            for cid in entity_callers.get(entity.id, []):
                if cid in self.by_id:
                    caller_entity = self.entities[self.by_id[cid]]
                    caller_names.append(f"{caller_entity.qualified_name}:{caller_entity.start_line}")
                else:
                    caller_names.append(cid)

            callee_names = []
            for cid in entity_callees.get(entity.id, []):
                if cid in self.by_id:
                    callee_entity = self.entities[self.by_id[cid]]
                    callee_names.append(f"{callee_entity.qualified_name}:{callee_entity.start_line}")
                else:
                    callee_names.append(cid)

            result = QueryResult(
                entity=entity,
                score=score,
                callers=caller_names,
                callees=callee_names,
            )
            results.append(result)

        return QueryResults(query=query_text, results=results)

    def get_entity(self, entity_id: str) -> Optional[CodeEntity]:
        """Get entity by ID."""
        idx = self.by_id.get(entity_id)
        if idx is not None:
            return self.entities[idx]
        return None

    def get_entities_in_file(self, file_path: str) -> list[CodeEntity]:
        """Get all entities in a file."""
        indices = self.by_file.get(file_path, [])
        return [self.entities[i] for i in indices]

    def save(self, path: str | Path):
        """
        Save index to file.

        Args:
            path: Output file path (.index extension recommended)
        """
        path = Path(path)

        data = {
            "version": "1.0",
            "entities": [e.to_dict() for e in self.entities],
            "embeddings": self.embeddings.tobytes(),
            "embeddings_shape": self.embeddings.shape,
            "embeddings_dtype": str(self.embeddings.dtype),
            "callers": self.callers,
            "callees": self.callees,
            "metadata": self.metadata,
        }

        # Compress with gzip
        with gzip.open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "CodebaseIndex":
        """
        Load index from file.

        Args:
            path: Index file path
            device: Device to use for embedder ("cpu", "cuda", "auto")

        Returns:
            CodebaseIndex instance
        """
        path = Path(path)

        with gzip.open(path, "rb") as f:
            data = pickle.load(f)

        entities = [CodeEntity.from_dict(d) for d in data["entities"]]

        embeddings = np.frombuffer(
            data["embeddings"], dtype=data.get("embeddings_dtype", "int8")
        ).reshape(data["embeddings_shape"])

        return cls(
            entities=entities,
            embeddings=embeddings,
            callers=data["callers"],
            callees=data["callees"],
            metadata=data.get("metadata", {}),
            device=device,
        )

    def __len__(self) -> int:
        return len(self.entities)

    # =========================================================================
    # Incremental Updates
    # =========================================================================

    def get_by_file(self, file_path: str) -> list[CodeEntity]:
        """Get all entities from a file (alias for get_entities_in_file)."""
        return self.get_entities_in_file(file_path)

    def remove_file(self, file_path: str) -> int:
        """
        Remove all entities from a file.

        Returns number of entities removed.
        """
        indices = self.by_file.get(file_path, [])
        if not indices:
            return 0

        # Get entity IDs to remove
        entity_ids = {self.entities[i].id for i in indices}

        # Remove from callers/callees
        for eid in entity_ids:
            self.callers.pop(eid, None)
            self.callees.pop(eid, None)

        # Remove references to these entities from other callers/callees
        for caller_id in list(self.callers.keys()):
            self.callers[caller_id] = [c for c in self.callers[caller_id] if c not in entity_ids]
        for callee_id in list(self.callees.keys()):
            self.callees[callee_id] = [c for c in self.callees[callee_id] if c not in entity_ids]

        # Remove entities and embeddings (keep others, compact later)
        keep_mask = np.ones(len(self.entities), dtype=bool)
        for idx in indices:
            keep_mask[idx] = False

        self.entities = [e for i, e in enumerate(self.entities) if keep_mask[i]]
        self.embeddings = self.embeddings[keep_mask]

        # Rebuild indices
        self._rebuild_indices()

        return len(indices)

    def add_file(self, file_path: str) -> int:
        """
        Parse and add a file to the index.

        Returns number of entities added.
        """
        # Ensure embedder is loaded
        if self._embedder is None:
            if "checkpoint" in self.metadata:
                self._embedder = FSQEmbedder(self.metadata["checkpoint"], device=self._device)
            else:
                raise ValueError("No embedder available")

        # Extract entities from file
        extractor = EntityExtractor()
        new_entities = extractor.extract_file(file_path)

        if not new_entities:
            return 0

        # Generate embeddings for new entities
        texts = [e.embedding_text() for e in new_entities]
        new_embeddings = self._embedder.encode(texts)

        # Append to existing
        start_idx = len(self.entities)
        self.entities.extend(new_entities)
        self.embeddings = np.vstack([self.embeddings, new_embeddings]) if len(self.embeddings) > 0 else new_embeddings

        # Update indices for new entities
        for i, entity in enumerate(new_entities):
            idx = start_idx + i
            self.by_id[entity.id] = idx

            if entity.qualified_name not in self.by_name:
                self.by_name[entity.qualified_name] = []
            self.by_name[entity.qualified_name].append(idx)

            if entity.file_path not in self.by_file:
                self.by_file[entity.file_path] = []
            self.by_file[entity.file_path].append(idx)

        # Initialize call graph entries for new entities
        # (full call graph requires context of whole codebase - skip for incremental)
        for entity in new_entities:
            if entity.id not in self.callers:
                self.callers[entity.id] = []
            if entity.id not in self.callees:
                self.callees[entity.id] = []

        # Update search index
        self._search = SemanticSearch(self.embeddings, self.entities, device=self._device)

        return len(new_entities)

    def _rebuild_indices(self):
        """Rebuild lookup indices after modification."""
        self.by_id = {e.id: i for i, e in enumerate(self.entities)}
        self.by_name = {}
        self.by_file = {}

        for i, entity in enumerate(self.entities):
            if entity.qualified_name not in self.by_name:
                self.by_name[entity.qualified_name] = []
            self.by_name[entity.qualified_name].append(i)

            if entity.file_path not in self.by_file:
                self.by_file[entity.file_path] = []
            self.by_file[entity.file_path].append(i)

        # Rebuild search
        self._search = SemanticSearch(self.embeddings, self.entities, device=self._device)

    def stats(self) -> dict:
        """Get index statistics."""
        type_counts = {}
        for entity in self.entities:
            type_counts[entity.type] = type_counts.get(entity.type, 0) + 1

        total_edges = sum(len(v) for v in self.callees.values())

        return {
            "num_entities": len(self.entities),
            "type_counts": type_counts,
            "num_files": len(self.by_file),
            "num_call_edges": total_edges,
            "embedding_dim": self.embeddings.shape[1] if len(self.embeddings) > 0 else 0,
            "storage_bytes": self.embeddings.nbytes,
        }
