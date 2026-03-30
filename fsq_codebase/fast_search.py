"""
Fast int8 search for FSQ embeddings.

Key optimizations:
1. Direct int8 matmul (torch._int_mm on GPU AND CPU with VNNI)
2. No dimension loops - fully vectorized
3. 512-bit aligned pre-packing for SIMD efficiency
4. Batch processing for memory efficiency

Hardware acceleration:
- GPU: cuBLAS int8 (Tensor Cores on Ampere+)
- CPU: oneDNN VNNI (VPDPBUSD instruction on Cascade Lake+)
"""

import torch
import numpy as np
from typing import Optional, Tuple

# SIMD alignment constants
VNNI_REGISTER_BITS = 512
VNNI_INT8_PER_REG = VNNI_REGISTER_BITS // 8  # 64 int8 values per register
INT8_PER_UINT64 = 8  # 8 int8 values pack into one uint64


def pad_to_simd(dim: int, alignment: int = VNNI_INT8_PER_REG) -> int:
    """Pad dimension to SIMD alignment boundary."""
    return ((dim + alignment - 1) // alignment) * alignment


def pack_int8_to_uint64(codes: np.ndarray) -> np.ndarray:
    """
    Pack int8 codes into uint64 for efficient memory access.

    8 int8 values → 1 uint64
    [batch, dim] int8 → [batch, dim//8] uint64

    Dimension must be divisible by 8.
    """
    assert codes.dtype == np.int8, f"Expected int8, got {codes.dtype}"
    assert codes.shape[1] % 8 == 0, f"Dim {codes.shape[1]} not divisible by 8"

    # View as uint64 (8 bytes = 8 int8 = 1 uint64)
    return codes.view(np.uint64)


def unpack_uint64_to_int8(packed: np.ndarray, original_dim: int = None) -> np.ndarray:
    """
    Unpack uint64 back to int8.

    [batch, dim//8] uint64 → [batch, dim] int8
    """
    assert packed.dtype == np.uint64, f"Expected uint64, got {packed.dtype}"
    return packed.view(np.int8)


def pad_and_pack(codes: np.ndarray, levels: int = 256) -> Tuple[np.ndarray, int]:
    """
    Full pipeline: FSQ codes → int8 → pad to 64 → pack to uint64.

    Args:
        codes: [batch, dim] uint8 FSQ codes (0 to levels-1)
        levels: FSQ quantization levels

    Returns:
        packed: [batch, padded_dim//8] uint64
        original_dim: original dimension before padding
    """
    original_dim = codes.shape[1]

    # Convert to signed int8
    int8_codes = fsq_to_int8(codes, levels)

    # Pad to multiple of 64 (512-bit SIMD alignment)
    padded_dim = pad_to_simd(original_dim, VNNI_INT8_PER_REG)
    if padded_dim > original_dim:
        padded = np.zeros((codes.shape[0], padded_dim), dtype=np.int8)
        padded[:, :original_dim] = int8_codes
        int8_codes = padded

    # Pack 8 int8 → 1 uint64
    packed = pack_int8_to_uint64(int8_codes)

    return packed, original_dim


def pad_codes_simd(codes: np.ndarray, alignment: int = VNNI_INT8_PER_REG) -> np.ndarray:
    """
    Pad codes to SIMD alignment for maximum VNNI performance.

    Args:
        codes: [n, dim] int8 codes
        alignment: SIMD width (default 64 for AVX-512)

    Returns:
        Padded codes [n, padded_dim] with zeros in padding
    """
    dim = codes.shape[1]
    padded_dim = pad_to_simd(dim, alignment)

    if padded_dim == dim:
        return codes  # Already aligned

    padded = np.zeros((codes.shape[0], padded_dim), dtype=codes.dtype)
    padded[:, :dim] = codes
    return padded


def get_recommended_dim(min_dim: int) -> int:
    """
    Get recommended embedding dimension for SIMD efficiency.

    Common aligned dimensions:
    - 64: 1 AVX-512 register
    - 128: 2 registers
    - 192: 3 registers (good for 110M model)
    - 256: 4 registers (matches typical transformer hidden dim)
    """
    return pad_to_simd(min_dim)


def fsq_to_int8(codes: np.ndarray, levels: int = 256) -> np.ndarray:
    """
    Convert FSQ codes (0 to levels-1) to signed int8 for fast matmul.

    For 256 levels: 0-255 -> -128 to 127 (subtract 128)
    For 8 levels: 0-7 -> -4 to 3 (subtract 4)
    """
    offset = levels // 2
    return (codes.astype(np.int16) - offset).astype(np.int8)


def int8_to_fsq(int8_codes: np.ndarray, levels: int = 256) -> np.ndarray:
    """Convert back from int8 to FSQ codes."""
    offset = levels // 2
    return (int8_codes.astype(np.int16) + offset).astype(np.uint8)


class FastInt8Search:
    """
    Fast similarity search on int8 FSQ codes.

    Uses native int8 matmul:
    - GPU: torch._int_mm (cuBLAS int8, uses Tensor Cores on Ampere+)
    - CPU: numpy matmul (uses AVX-512/VNNI if available)
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.use_gpu = device == "cuda" and torch.cuda.is_available()

    def search_gpu(
        self,
        queries: np.ndarray,  # [n_queries, dim] int8
        corpus: np.ndarray,   # [n_corpus, dim] int8
        k: int = 10,
        batch_size: int = 1024,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        GPU int8 search using torch._int_mm (cuBLAS).

        Returns:
            scores: [n_queries, k] similarity scores
            indices: [n_queries, k] corpus indices
        """
        n_queries = queries.shape[0]
        n_corpus = corpus.shape[0]

        # Move corpus to GPU once
        corpus_t = torch.from_numpy(corpus).to('cuda')
        corpus_t_T = corpus_t.T.contiguous()  # [dim, n_corpus] for matmul

        all_scores = []
        all_indices = []

        for i in range(0, n_queries, batch_size):
            batch = queries[i:i+batch_size]
            queries_t = torch.from_numpy(batch).to('cuda')

            # int8 matmul: [batch, dim] x [dim, n_corpus] -> [batch, n_corpus]
            # torch._int_mm returns int32
            sims_int32 = torch._int_mm(queries_t, corpus_t_T)

            # Get top-k (no need to convert to float for argmax)
            topk = torch.topk(sims_int32, k=min(k, n_corpus), dim=1)

            all_scores.append(topk.values.cpu().numpy())
            all_indices.append(topk.indices.cpu().numpy())

        return np.vstack(all_scores), np.vstack(all_indices)

    def search_cpu(
        self,
        queries: np.ndarray,  # [n_queries, dim] int8
        corpus: np.ndarray,   # [n_corpus, dim] int8
        k: int = 10,
        batch_size: int = 256,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        CPU int8 search using torch._int_mm (oneDNN VNNI accelerated).

        Uses VPDPBUSD instruction on Cascade Lake+ CPUs for native int8x8->int32.
        """
        n_queries = queries.shape[0]
        n_corpus = corpus.shape[0]

        # Convert to torch tensors (stays on CPU)
        corpus_t = torch.from_numpy(corpus)
        corpus_t_T = corpus_t.T.contiguous()  # [dim, n_corpus]

        all_scores = []
        all_indices = []

        for i in range(0, n_queries, batch_size):
            batch = queries[i:i+batch_size]
            queries_t = torch.from_numpy(batch)

            # int8 matmul via oneDNN - uses VNNI on supported CPUs
            sims_int32 = torch._int_mm(queries_t, corpus_t_T)

            # Partial sort for top-k (faster than full sort)
            if k < n_corpus:
                # torch.topk is efficient
                topk = torch.topk(sims_int32, k=k, dim=1)
                all_scores.append(topk.values.numpy())
                all_indices.append(topk.indices.numpy())
            else:
                indices = torch.argsort(sims_int32, dim=1, descending=True)[:, :k]
                scores = torch.gather(sims_int32, 1, indices)
                all_scores.append(scores.numpy())
                all_indices.append(indices.numpy())

        return np.vstack(all_scores), np.vstack(all_indices)

    def search(
        self,
        queries: np.ndarray,
        corpus: np.ndarray,
        k: int = 10,
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for similar items. Auto-selects GPU or CPU.

        Args:
            queries: [n_queries, dim] int8 codes
            corpus: [n_corpus, dim] int8 codes
            k: number of results per query
            batch_size: batch size for processing (auto if None)

        Returns:
            scores: [n_queries, k] similarity scores (int32)
            indices: [n_queries, k] corpus indices
        """
        if self.use_gpu:
            bs = batch_size or 1024
            return self.search_gpu(queries, corpus, k, bs)
        else:
            bs = batch_size or 256
            return self.search_cpu(queries, corpus, k, bs)


class FastInt8SearchNormalized:
    """
    Fast cosine similarity search with pre-computed norms.

    For true cosine similarity, we need to normalize by vector norms.
    This class pre-computes norms for the corpus and normalizes on-the-fly
    for queries.
    """

    def __init__(self, corpus: np.ndarray, device: str = "cuda"):
        """
        Initialize with corpus codes.

        Args:
            corpus: [n_corpus, dim] int8 codes
            device: 'cuda' or 'cpu'
        """
        self.corpus = corpus
        self.device = device
        self.use_gpu = device == "cuda" and torch.cuda.is_available()

        # Pre-compute corpus norms (float32 for precision)
        # ||x||^2 = sum(x_i^2)
        self.corpus_norms = np.sqrt(
            np.sum(corpus.astype(np.float32) ** 2, axis=1)
        )  # [n_corpus]

        if self.use_gpu:
            self.corpus_t = torch.from_numpy(corpus).to('cuda')
            self.corpus_t_T = self.corpus_t.T.contiguous()
            self.corpus_norms_t = torch.from_numpy(self.corpus_norms).to('cuda')

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        batch_size: int = 1024,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search with cosine similarity normalization.

        Returns:
            scores: [n_queries, k] cosine similarities (float32)
            indices: [n_queries, k] corpus indices
        """
        if self.use_gpu:
            return self._search_gpu(queries, k, batch_size)
        else:
            return self._search_cpu(queries, k, batch_size)

    def _search_gpu(self, queries: np.ndarray, k: int, batch_size: int):
        n_queries = queries.shape[0]
        n_corpus = self.corpus.shape[0]
        k = min(k, n_corpus)

        all_scores = []
        all_indices = []

        for i in range(0, n_queries, batch_size):
            batch = queries[i:i+batch_size]
            queries_t = torch.from_numpy(batch).to('cuda')

            # Compute query norms
            query_norms = torch.sqrt(
                torch.sum(queries_t.float() ** 2, dim=1)
            )  # [batch]

            # int8 matmul for dot products
            dots = torch._int_mm(queries_t, self.corpus_t_T).float()  # [batch, n_corpus]

            # Normalize to cosine similarity
            # cos_sim = dot / (||q|| * ||c||)
            sims = dots / (query_norms[:, None] * self.corpus_norms_t[None, :] + 1e-8)

            # Top-k
            topk = torch.topk(sims, k=k, dim=1)
            all_scores.append(topk.values.cpu().numpy())
            all_indices.append(topk.indices.cpu().numpy())

        return np.vstack(all_scores), np.vstack(all_indices)

    def _search_cpu(self, queries: np.ndarray, k: int, batch_size: int):
        n_queries = queries.shape[0]
        n_corpus = self.corpus.shape[0]
        k = min(k, n_corpus)
        corpus_T = self.corpus.T

        all_scores = []
        all_indices = []

        for i in range(0, n_queries, batch_size):
            batch = queries[i:i+batch_size]

            # Query norms
            query_norms = np.sqrt(np.sum(batch.astype(np.float32) ** 2, axis=1))

            # int16 matmul (int8 @ int8 promoted)
            dots = batch.astype(np.int16) @ corpus_T.astype(np.int16)

            # Cosine similarity
            sims = dots.astype(np.float32) / (
                query_norms[:, None] * self.corpus_norms[None, :] + 1e-8
            )

            # Top-k with partial sort
            if k < n_corpus:
                top_k_unsorted = np.argpartition(-sims, k, axis=1)[:, :k]
                top_k_scores = np.take_along_axis(sims, top_k_unsorted, axis=1)
                sorted_within_k = np.argsort(-top_k_scores, axis=1)
                indices = np.take_along_axis(top_k_unsorted, sorted_within_k, axis=1)
                scores = np.take_along_axis(top_k_scores, sorted_within_k, axis=1)
            else:
                indices = np.argsort(-sims, axis=1)[:, :k]
                scores = np.take_along_axis(sims, indices, axis=1)

            all_scores.append(scores)
            all_indices.append(indices)

        return np.vstack(all_scores), np.vstack(all_indices)


class FastInt8SearchPrepacked:
    """
    Maximum performance int8 search with pre-packed corpus.

    Optimizations:
    1. Corpus pre-transposed and stored as contiguous tensor
    2. Dimensions padded to 64-byte (512-bit) alignment for VNNI
    3. Corpus kept on target device (no repeated transfers)
    4. Pre-computed norms for cosine similarity
    5. Auto-unpacks uint64 → int8 (zero-copy)
    """

    def __init__(self, corpus: np.ndarray, device: str = "auto"):
        """
        Initialize with pre-packed corpus.

        Args:
            corpus: [n_corpus, dim] int8 codes OR [n_corpus, dim//8] uint64 packed
            device: 'cuda', 'cpu', or 'auto'
        """
        # Auto-unpack uint64 → int8 (zero-copy view)
        if corpus.dtype == np.uint64:
            corpus = corpus.view(np.int8)

        self.n_corpus = corpus.shape[0]
        self.dim = corpus.shape[1]

        # Determine device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.use_gpu = device == "cuda"

        # Pad dimensions to 64-byte alignment for VNNI
        self.padded_dim = pad_to_simd(self.dim, VNNI_INT8_PER_REG)

        # torch._int_mm requires mat2.size(1) to be a multiple of 8
        # We pad corpus count and track original size for result filtering
        self.padded_n_corpus = ((self.n_corpus + 7) // 8) * 8

        if self.padded_dim > self.dim or self.padded_n_corpus > self.n_corpus:
            # Pad corpus with zeros (both dimension and count)
            padded_corpus = np.zeros((self.padded_n_corpus, self.padded_dim), dtype=np.int8)
            padded_corpus[:self.n_corpus, :self.dim] = corpus
            corpus = padded_corpus

        # Pre-pack corpus: transpose and make contiguous
        # Shape: [padded_dim, padded_n_corpus] for efficient matmul
        corpus_t = torch.from_numpy(corpus)
        self.corpus_T = corpus_t.T.contiguous().to(device)

        # Pre-compute corpus norms (for cosine similarity)
        # Use float32 for precision
        self.corpus_norms = torch.sqrt(
            torch.sum(corpus_t.float() ** 2, dim=1)
        ).to(device)  # [n_corpus]

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        batch_size: int = 1024,
        normalize: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for similar items.

        Args:
            queries: [n_queries, dim] int8 OR [n_queries, dim//8] uint64 packed
            k: number of results per query
            batch_size: batch size for processing
            normalize: if True, return cosine similarity; if False, return dot product

        Returns:
            scores: [n_queries, k] similarity scores
            indices: [n_queries, k] corpus indices
        """
        # Auto-unpack uint64 → int8 (zero-copy view)
        if queries.dtype == np.uint64:
            queries = queries.view(np.int8)

        n_queries = queries.shape[0]
        k = min(k, self.n_corpus)

        # Pad queries to match corpus
        if self.padded_dim > self.dim:
            padded_queries = np.zeros((n_queries, self.padded_dim), dtype=np.int8)
            padded_queries[:, :self.dim] = queries
            queries = padded_queries

        all_scores = []
        all_indices = []

        # torch._int_mm requires batch size > 16, so we need to track if we pad
        MIN_BATCH = 17

        for i in range(0, n_queries, batch_size):
            batch = queries[i:i+batch_size]
            actual_batch_size = batch.shape[0]

            # Pad batch to minimum size if needed (torch._int_mm requires > 16)
            if actual_batch_size < MIN_BATCH:
                padded_batch = np.zeros((MIN_BATCH, batch.shape[1]), dtype=np.int8)
                padded_batch[:actual_batch_size] = batch
                batch = padded_batch

            queries_t = torch.from_numpy(batch).to(self.device)

            # int8 matmul: [batch, padded_dim] x [padded_dim, n_corpus] -> [batch, n_corpus]
            sims_int32 = torch._int_mm(queries_t, self.corpus_T)

            if normalize:
                # Compute query norms and normalize
                query_norms = torch.sqrt(torch.sum(queries_t.float() ** 2, dim=1))
                sims = sims_int32.float() / (
                    query_norms[:, None] * self.corpus_norms[None, :] + 1e-8
                )
            else:
                sims = sims_int32.float()

            # Mask out padded corpus entries (set to -inf so they won't be in topk)
            if self.padded_n_corpus > self.n_corpus:
                sims[:, self.n_corpus:] = float('-inf')

            # Top-k
            topk = torch.topk(sims, k=k, dim=1)

            # Slice back to actual batch size if we padded
            scores_np = topk.values.cpu().numpy()[:actual_batch_size]
            indices_np = topk.indices.cpu().numpy()[:actual_batch_size]
            all_scores.append(scores_np)
            all_indices.append(indices_np)

        return np.vstack(all_scores), np.vstack(all_indices)

    def memory_usage_mb(self) -> float:
        """Return memory usage in MB."""
        corpus_bytes = self.n_corpus * self.padded_dim  # int8
        norms_bytes = self.n_corpus * 4  # float32
        return (corpus_bytes + norms_bytes) / (1024 * 1024)


def benchmark():
    """Benchmark fast search vs old LUT method."""
    import time
    from fsq import IntegerSimilarity

    print("=" * 60)
    print("Fast Int8 Search Benchmark")
    print("=" * 60)
    print(f"SIMD alignment: {VNNI_INT8_PER_REG} int8 values (512-bit)")
    print()

    # Test sizes
    dims = [96, 256]
    corpus_sizes = [10000, 100000, 1000000]
    n_queries = 100

    for dim in dims:
        for n_corpus in corpus_sizes:
            print(f"\n{'='*60}")
            print(f"dim={dim}, corpus={n_corpus:,}, queries={n_queries}")
            print(f"Padded dim: {pad_to_simd(dim)} (alignment: {VNNI_INT8_PER_REG})")
            print("-" * 60)

            # Generate random int8 codes
            np.random.seed(42)
            queries = np.random.randint(-128, 127, (n_queries, dim), dtype=np.int8)
            corpus = np.random.randint(-128, 127, (n_corpus, dim), dtype=np.int8)

            # Old LUT method (only for small corpus)
            if n_corpus <= 10000:
                int_sim = IntegerSimilarity(levels=256)
                queries_old = (queries.astype(np.int16) + 128).astype(np.uint8)
                corpus_old = (corpus.astype(np.int16) + 128).astype(np.uint8)

                t0 = time.perf_counter()
                _ = int_sim.cosine_similarity_int(queries_old, corpus_old)
                old_time = time.perf_counter() - t0
                print(f"Old LUT:         {old_time*1000:8.2f}ms")

            # Prepacked CPU (VNNI optimized)
            prepacked_cpu = FastInt8SearchPrepacked(corpus, device="cpu")
            # Warmup
            _ = prepacked_cpu.search(queries, k=10)
            t0 = time.perf_counter()
            scores_pp_cpu, indices_pp_cpu = prepacked_cpu.search(queries, k=10)
            pp_cpu_time = time.perf_counter() - t0
            print(f"Prepacked CPU:   {pp_cpu_time*1000:8.2f}ms (VNNI)")

            if n_corpus <= 10000:
                speedup = old_time / pp_cpu_time
                print(f"  vs Old LUT: {speedup:.1f}x faster")

            # GPU methods (if available)
            if torch.cuda.is_available():
                # Prepacked GPU
                prepacked_gpu = FastInt8SearchPrepacked(corpus, device="cuda")
                # Warmup
                _ = prepacked_gpu.search(queries, k=10)
                torch.cuda.synchronize()

                t0 = time.perf_counter()
                scores_pp_gpu, indices_pp_gpu = prepacked_gpu.search(queries, k=10)
                torch.cuda.synchronize()
                pp_gpu_time = time.perf_counter() - t0
                print(f"Prepacked GPU:   {pp_gpu_time*1000:8.2f}ms (cuBLAS)")

                gpu_vs_cpu = pp_cpu_time / pp_gpu_time
                print(f"  GPU vs CPU: {gpu_vs_cpu:.1f}x faster")

                if n_corpus <= 10000:
                    vs_old = old_time / pp_gpu_time
                    print(f"  vs Old LUT: {vs_old:.0f}x faster")

            # Memory usage
            print(f"\nMemory: {prepacked_cpu.memory_usage_mb():.2f} MB (corpus)")


if __name__ == "__main__":
    benchmark()
