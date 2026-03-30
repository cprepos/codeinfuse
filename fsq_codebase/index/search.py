"""
Fast int8 semantic search over FSQ embeddings.

Uses FastInt8SearchPrepacked for hardware-accelerated search:
- CUDA: cuBLAS int8 matmul
- ROCm: rocBLAS int8 matmul
- CPU: VNNI/AVX-512 int8 matmul
"""

import numpy as np
from typing import Optional

from ..entities import CodeEntity
from ..fast_search import FastInt8SearchPrepacked


class SemanticSearch:
    """
    Fast int8 semantic search using FSQ embeddings.

    Hardware-accelerated on CUDA/ROCm/CPU with VNNI.
    """

    def __init__(
        self,
        embeddings: np.ndarray,
        entities: list[CodeEntity],
        device: str = "auto",
    ):
        """
        Initialize search index with int8 acceleration.

        Args:
            embeddings: int8 embeddings [n_entities, dim]
            entities: List of entities (same order as embeddings)
            device: 'cuda', 'cpu', or 'auto'
        """
        self.entities = entities
        self._searcher = FastInt8SearchPrepacked(embeddings, device=device)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        filter_types: Optional[list[str]] = None,
    ) -> list[tuple[int, float]]:
        """
        Search for similar entities (instant).

        Args:
            query_embedding: Query embedding [dim] or [1, dim] int8
            top_k: Number of results
            filter_types: Only return entities of these types

        Returns:
            List of (index, score) tuples
        """
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if filter_types:
            # Filter search: get more results then filter
            scores, indices = self._searcher.search(
                query_embedding, k=min(top_k * 10, len(self.entities))
            )
            results = []
            for idx, score in zip(indices[0], scores[0]):
                if self.entities[idx].type in filter_types:
                    results.append((int(idx), float(score)))
                    if len(results) >= top_k:
                        break
            return results
        else:
            # Direct search
            scores, indices = self._searcher.search(query_embedding, k=top_k)
            return [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0])]

    def search_batch(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10,
    ) -> list[list[tuple[int, float]]]:
        """
        Batch search for similar entities (vectorized).

        Args:
            query_embeddings: Query embeddings [n_queries, dim] int8
            top_k: Number of results per query

        Returns:
            List of result lists, each containing (index, score) tuples
        """
        scores, indices = self._searcher.search(query_embeddings, k=top_k)

        results = []
        for i in range(len(query_embeddings)):
            results.append([
                (int(idx), float(score))
                for idx, score in zip(indices[i], scores[i])
            ])
        return results
