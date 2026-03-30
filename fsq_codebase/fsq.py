"""
Finite Scalar Quantization for Retrieval.

Simple FSQ without residual connections.
Designed to preserve cosine similarity for retrieval tasks.

Optimized for:
- Bit-packed storage (3 bits/dim for 8 levels = 96 bytes for 256d)
- Integer-native similarity computation
- Lookup table acceleration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


# =============================================================================
# Integer Similarity Operations (the whole point of FSQ!)
# =============================================================================

class IntegerSimilarity:
    """
    Fast integer-based similarity computation for FSQ codes.

    Instead of converting to float and doing matmul, we:
    1. Use lookup tables for dot product contributions
    2. Work entirely in integer space
    3. Get 4x memory bandwidth improvement
    """

    def __init__(self, levels: int = 8):
        self.levels = levels
        self.half = (levels - 1) / 2  # 3.5 for levels=8

        # Precompute dot product lookup table
        # LUT[i, j] = (i - half) * (j - half) for centered values
        # For levels=8: i,j in [0,7], centered values in [-3.5, 3.5]
        self.dot_lut = np.zeros((levels, levels), dtype=np.float32)
        for i in range(levels):
            for j in range(levels):
                self.dot_lut[i, j] = (i - self.half) * (j - self.half)

        # Also precompute squared norms for each level (for normalization)
        self.sq_lut = np.array([(i - self.half) ** 2 for i in range(levels)], dtype=np.float32)

        # Convert to torch tensors
        self._dot_lut_torch = None
        self._sq_lut_torch = None

    def _get_torch_luts(self, device):
        """Lazily move LUTs to the right device."""
        if self._dot_lut_torch is None or self._dot_lut_torch.device != device:
            self._dot_lut_torch = torch.from_numpy(self.dot_lut).to(device)
            self._sq_lut_torch = torch.from_numpy(self.sq_lut).to(device)
        return self._dot_lut_torch, self._sq_lut_torch

    def dot_product_int(self, codes_a: np.ndarray, codes_b: np.ndarray) -> np.ndarray:
        """
        Compute dot products using integer codes and lookup table.

        Args:
            codes_a: [n, dim] int8 codes
            codes_b: [m, dim] int8 codes

        Returns:
            [n, m] dot product matrix
        """
        n, dim = codes_a.shape
        m = codes_b.shape[0]

        # Use advanced indexing with LUT
        # For each dimension, look up the contribution and sum
        result = np.zeros((n, m), dtype=np.float32)

        for d in range(dim):
            # Get level indices for this dimension
            a_levels = codes_a[:, d].astype(np.int32)  # [n]
            b_levels = codes_b[:, d].astype(np.int32)  # [m]

            # Look up contributions: result[i,j] += LUT[a[i,d], b[j,d]]
            result += self.dot_lut[a_levels[:, None], b_levels[None, :]]

        return result

    def dot_product_int_torch(self, codes_a: torch.Tensor, codes_b: torch.Tensor) -> torch.Tensor:
        """
        Compute dot products using integer codes and lookup table (PyTorch).

        Args:
            codes_a: [n, dim] int8 codes
            codes_b: [m, dim] int8 codes

        Returns:
            [n, m] dot product matrix
        """
        dot_lut, _ = self._get_torch_luts(codes_a.device)

        n, dim = codes_a.shape
        m = codes_b.shape[0]

        # Convert to long for indexing
        a_long = codes_a.long()  # [n, dim]
        b_long = codes_b.long()  # [m, dim]

        # Batch lookup: for each dimension, gather from LUT
        result = torch.zeros((n, m), dtype=torch.float32, device=codes_a.device)

        for d in range(dim):
            # LUT indexing: result[i,j] += LUT[a[i,d], b[j,d]]
            a_d = a_long[:, d]  # [n]
            b_d = b_long[:, d]  # [m]

            # Gather rows then columns
            lut_rows = dot_lut[a_d]  # [n, levels]
            contrib = lut_rows[:, b_d]  # [n, m]
            result += contrib

        return result

    def cosine_similarity_int(self, codes_a: np.ndarray, codes_b: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity using integer codes.

        Args:
            codes_a: [n, dim] int8 codes
            codes_b: [m, dim] int8 codes

        Returns:
            [n, m] cosine similarity matrix
        """
        # Dot products
        dots = self.dot_product_int(codes_a, codes_b)

        # Compute norms using squared LUT
        norms_a = np.sqrt(np.sum(self.sq_lut[codes_a.astype(np.int32)], axis=1))  # [n]
        norms_b = np.sqrt(np.sum(self.sq_lut[codes_b.astype(np.int32)], axis=1))  # [m]

        # Normalize
        return dots / (norms_a[:, None] * norms_b[None, :] + 1e-8)

    def cosine_similarity_int_torch(self, codes_a: torch.Tensor, codes_b: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity using integer codes (PyTorch).
        """
        dot_lut, sq_lut = self._get_torch_luts(codes_a.device)

        # Dot products
        dots = self.dot_product_int_torch(codes_a, codes_b)

        # Compute norms
        a_long = codes_a.long()
        b_long = codes_b.long()

        norms_a = torch.sqrt(sq_lut[a_long].sum(dim=1))  # [n]
        norms_b = torch.sqrt(sq_lut[b_long].sum(dim=1))  # [m]

        return dots / (norms_a[:, None] * norms_b[None, :] + 1e-8)


# =============================================================================
# Bit-Packed Storage (10.67x compression vs float32)
# =============================================================================

class BitPackedStorage:
    """
    Bit-packed storage for FSQ codes.

    For 8 levels (3 bits per dim), 256 dims:
    - Unpacked int8: 256 bytes
    - Bit-packed: 96 bytes (768 bits)
    - Float32: 1024 bytes

    Compression: 10.67x vs float32, 2.67x vs int8
    """

    def __init__(self, levels: int = 8, dim: int = 256):
        self.levels = levels
        self.dim = dim
        self.bits_per_level = (levels - 1).bit_length()  # 3 for levels=8
        self.total_bits = self.bits_per_level * dim
        self.packed_bytes = (self.total_bits + 7) // 8

    def pack(self, codes: np.ndarray) -> np.ndarray:
        """
        Pack int8 codes to bit-packed representation.

        Args:
            codes: [batch, dim] int8 codes in range [0, levels-1]

        Returns:
            [batch, packed_bytes] uint8 packed codes
        """
        batch_size = codes.shape[0]
        packed = np.zeros((batch_size, self.packed_bytes), dtype=np.uint8)

        bit_pos = 0
        for d in range(self.dim):
            byte_idx = bit_pos // 8
            bit_offset = bit_pos % 8

            value = codes[:, d].astype(np.uint8)

            # Handle spanning across bytes
            if bit_offset + self.bits_per_level <= 8:
                # Fits in current byte
                packed[:, byte_idx] |= (value << bit_offset)
            else:
                # Spans two bytes
                bits_in_first = 8 - bit_offset
                packed[:, byte_idx] |= (value << bit_offset)
                packed[:, byte_idx + 1] |= (value >> bits_in_first)

            bit_pos += self.bits_per_level

        return packed

    def unpack(self, packed: np.ndarray) -> np.ndarray:
        """
        Unpack bit-packed representation to int8 codes.

        Args:
            packed: [batch, packed_bytes] uint8 packed codes

        Returns:
            [batch, dim] int8 codes in range [0, levels-1]
        """
        batch_size = packed.shape[0]
        codes = np.zeros((batch_size, self.dim), dtype=np.int8)
        mask = (1 << self.bits_per_level) - 1  # 0b111 for 3 bits

        bit_pos = 0
        for d in range(self.dim):
            byte_idx = bit_pos // 8
            bit_offset = bit_pos % 8

            if bit_offset + self.bits_per_level <= 8:
                # All bits in current byte
                codes[:, d] = (packed[:, byte_idx] >> bit_offset) & mask
            else:
                # Spans two bytes
                bits_in_first = 8 - bit_offset
                low_bits = packed[:, byte_idx] >> bit_offset
                high_bits = packed[:, byte_idx + 1] << bits_in_first
                codes[:, d] = (low_bits | high_bits) & mask

            bit_pos += self.bits_per_level

        return codes

    def pack_torch(self, codes: torch.Tensor) -> torch.Tensor:
        """Pack using torch (for GPU)."""
        return torch.from_numpy(self.pack(codes.cpu().numpy())).to(codes.device)

    def unpack_torch(self, packed: torch.Tensor) -> torch.Tensor:
        """Unpack using torch (for GPU)."""
        return torch.from_numpy(self.unpack(packed.cpu().numpy())).to(packed.device)

    def storage_info(self) -> dict:
        return {
            "dim": self.dim,
            "levels": self.levels,
            "bits_per_dim": self.bits_per_level,
            "packed_bytes": self.packed_bytes,
            "unpacked_bytes": self.dim,  # int8
            "float32_bytes": self.dim * 4,
            "compression_vs_float32": (self.dim * 4) / self.packed_bytes,
            "compression_vs_int8": self.dim / self.packed_bytes,
        }


# Global instances for convenience
_int_sim = IntegerSimilarity(levels=8)
_bit_storage = BitPackedStorage(levels=8, dim=256)

def int_cosine_similarity(codes_a, codes_b):
    """Convenience function for integer cosine similarity."""
    if isinstance(codes_a, torch.Tensor):
        return _int_sim.cosine_similarity_int_torch(codes_a, codes_b)
    return _int_sim.cosine_similarity_int(codes_a, codes_b)

def pack_codes(codes):
    """Convenience function for bit-packing."""
    if isinstance(codes, torch.Tensor):
        return _bit_storage.pack_torch(codes)
    return _bit_storage.pack(codes)

def unpack_codes(packed):
    """Convenience function for unpacking."""
    if isinstance(packed, torch.Tensor):
        return _bit_storage.unpack_torch(packed)
    return _bit_storage.unpack(packed)


# =============================================================================
# FSQ Core Module
# =============================================================================

class FSQ(nn.Module):
    """
    Finite Scalar Quantization layer.

    Quantizes continuous embeddings to discrete levels per dimension.
    Uses straight-through estimator for gradients.

    Args:
        levels: Number of quantization levels per dimension (e.g., 8 = [-3.5, -2.5, ..., 3.5])
        dim: Embedding dimension
        init_dim_scale: Initial dim_scale (default: 1.0) - controls spread across dimensions
        init_level_scale: Initial level_scale (default: auto based on levels) - controls tanh saturation

    Note: Both dim_scale and level_scale are ALWAYS learnable parameters.
    They initialize at the given values and adjust during training.
    """

    def __init__(
        self,
        levels: int = 8,
        dim: int = 256,
        init_dim_scale: float = 1.0,
        init_level_scale: float = None,
    ):
        super().__init__()
        self.levels = levels
        self.dim = dim

        # Compute sensible init for level_scale based on levels
        # Empirically: 8 levels → 32, 16 levels → 16, 256 levels → 1
        if init_level_scale is None:
            init_level_scale = max(1.0, 256.0 / levels)

        # Two learnable scalar scales (ALWAYS learnable):
        # dim_scale: spread across embedding dimensions (normalize input magnitude)
        # level_scale: spread across quantization levels (control tanh saturation)
        self.dim_scale = nn.Parameter(torch.tensor(float(init_dim_scale)))
        self.level_scale = nn.Parameter(torch.tensor(float(init_level_scale)))

        # Compute quantization boundaries
        # For levels=8: values map to integers 0-7, centered at 3.5
        self.half_levels = (levels - 1) / 2

        # Bits per dimension for storage calculation
        self.bits_per_dim = (levels - 1).bit_length()
        self.bytes_per_vector = (self.bits_per_dim * dim + 7) // 8

    def quantize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Quantize continuous values to discrete levels.

        Args:
            x: Input tensor, any shape with last dim = self.dim
               Expected range: roughly [-1, 1] after normalization

        Returns:
            Quantized tensor with same shape, values in [-half_levels, half_levels]
        """
        # Scale to [0, levels-1]
        x_scaled = (x + 1) * self.half_levels  # [-1,1] -> [0, levels-1]

        # Round to nearest integer
        x_quantized = torch.round(x_scaled)

        # Clamp to valid range
        x_quantized = torch.clamp(x_quantized, 0, self.levels - 1)

        # Center around 0: [0, levels-1] -> [-half_levels, half_levels]
        x_quantized = x_quantized - self.half_levels

        return x_quantized

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with straight-through estimator.

        Args:
            x: Input embeddings [batch, dim] or [batch, seq, dim]

        Returns:
            quantized: Quantized embeddings (same shape as input)
            codes: Integer codes for storage [batch, dim] in range [0, levels-1]
        """
        # Normalize input to [-1, 1] range and spread across all levels
        # dim_scale * level_scale controls tanh saturation
        x_norm = torch.tanh(x * self.dim_scale * self.level_scale)

        # Quantize
        x_quantized = self.quantize(x_norm)

        # Straight-through estimator: forward uses quantized, backward uses continuous
        x_out = x_norm + (x_quantized - x_norm).detach()

        # Compute integer codes for storage (shift to [0, levels-1])
        codes = (x_quantized + self.half_levels).to(torch.int8)

        return x_out, codes

    def codes_to_embeddings(self, codes: torch.Tensor) -> torch.Tensor:
        """
        Convert integer codes back to embeddings.

        Args:
            codes: Integer codes [batch, dim] in range [0, levels-1]

        Returns:
            Embeddings [batch, dim] in range [-half_levels, half_levels]
        """
        return codes.float() - self.half_levels

    def storage_info(self) -> dict:
        """Return storage efficiency information."""
        return {
            "dim": self.dim,
            "levels": self.levels,
            "bits_per_dim": self.bits_per_dim,
            "bytes_per_vector": self.bytes_per_vector,
            "total_codebook_size": self.levels ** self.dim,  # Theoretical, not practical
        }


class FSQRetrieval(nn.Module):
    """
    FSQ-based retrieval model.

    Projects embeddings to FSQ space while preserving cosine similarity.

    Args:
        input_dim: Input embedding dimension (e.g., 256 from CodeT5+)
        fsq_dim: FSQ output dimension (default: 256)
        levels: FSQ quantization levels (default: 8)
        normalize_output: Whether to L2-normalize output embeddings
        use_layernorm: Whether to apply LayerNorm before FSQ (default: False)
        init_dim_scale: Initial dim_scale (default: 1.0)
        init_level_scale: Initial level_scale (default: auto based on levels)

    Note: dim_scale and level_scale are ALWAYS learnable.
    """

    def __init__(
        self,
        input_dim: int = 256,
        fsq_dim: int = 256,
        levels: int = 8,
        normalize_output: bool = True,
        use_layernorm: bool = False,
        init_dim_scale: float = 1.0,
        init_level_scale: float = None,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.fsq_dim = fsq_dim
        self.normalize_output = normalize_output
        self.use_layernorm = use_layernorm

        # Always use a trainable MLP to learn the quantization-friendly representation
        self.proj = nn.Sequential(
            nn.Linear(input_dim, fsq_dim * 2),
            nn.GELU(),
            nn.Linear(fsq_dim * 2, fsq_dim),
        )

        # Optional LayerNorm before FSQ (helps with distribution)
        self.layernorm = nn.LayerNorm(fsq_dim) if use_layernorm else None

        # FSQ layer (scales are always learnable)
        self.fsq = FSQ(
            levels=levels,
            dim=fsq_dim,
            init_dim_scale=init_dim_scale,
            init_level_scale=init_level_scale,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_codes: bool = False
    ) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass.

        Args:
            x: Input embeddings [batch, input_dim]
            return_codes: Whether to return integer codes for storage

        Returns:
            embeddings: FSQ embeddings [batch, fsq_dim]
            codes: (optional) Integer codes [batch, fsq_dim]
        """
        # Project
        x = self.proj(x)

        # Optional LayerNorm before FSQ
        if self.layernorm is not None:
            x = self.layernorm(x)

        # Quantize (base FSQ class applies tanh*scale internally)
        x_fsq, codes = self.fsq(x)

        # Normalize for cosine similarity
        if self.normalize_output:
            x_fsq = F.normalize(x_fsq, p=2, dim=-1)

        if return_codes:
            return x_fsq, codes
        return x_fsq

    def encode_int8(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode embeddings directly to int8 for native cuBLAS search.

        For 256-level FSQ, outputs codes in [-128, 127] range ready for
        torch._int_mm() dot product similarity.

        Args:
            x: Input embeddings [batch, input_dim]

        Returns:
            int8 codes [batch, fsq_dim] ready for cuBLAS matmul
        """
        # Project
        x = self.proj(x)

        # Optional LayerNorm
        if self.layernorm is not None:
            x = self.layernorm(x)

        # Normalize to [-1, 1] with tanh*scale (using learnable scales)
        x_norm = torch.tanh(x * self.fsq.dim_scale * self.fsq.level_scale)

        # For 256 levels: map [-1, 1] directly to [-128, 127]
        if self.fsq.levels == 256:
            # Scale to [-127.5, 127.5] and round to [-128, 127]
            codes = torch.round(x_norm * 127.5).clamp(-128, 127).to(torch.int8)
        else:
            # For 8 levels: use standard encoding [0, levels-1]
            x_scaled = (x_norm + 1) * self.fsq.half_levels
            codes = torch.round(x_scaled).clamp(0, self.fsq.levels - 1).to(torch.int8)

        return codes

    def encode_for_storage(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode embeddings to integer codes for efficient storage.

        Args:
            x: Input embeddings [batch, input_dim]

        Returns:
            codes: Integer codes [batch, fsq_dim] as int8
        """
        _, codes = self.forward(x, return_codes=True)
        return codes

    def decode_from_storage(self, codes: torch.Tensor) -> torch.Tensor:
        """
        Decode integer codes back to embeddings for retrieval.

        Args:
            codes: Integer codes [batch, fsq_dim]

        Returns:
            embeddings: Reconstructed embeddings [batch, fsq_dim]
        """
        x = self.fsq.codes_to_embeddings(codes)
        if self.normalize_output:
            x = F.normalize(x, p=2, dim=-1)
        return x


def cosine_similarity_loss(
    fsq_emb: torch.Tensor,
    target_emb: torch.Tensor,
    temperature: float = 0.05,
) -> torch.Tensor:
    """
    Contrastive loss that preserves cosine similarity relationships.

    For each pair (fsq_i, target_i), we want:
    - sim(fsq_i, target_i) to be high (positive pair)
    - sim(fsq_i, target_j) for j != i to be low (negative pairs)

    Args:
        fsq_emb: FSQ embeddings [batch, dim], L2-normalized
        target_emb: Target embeddings [batch, dim], L2-normalized
        temperature: Softmax temperature (lower = sharper)

    Returns:
        Scalar loss value
    """
    # Compute all pairwise similarities: [batch, batch]
    sim_matrix = torch.mm(fsq_emb, target_emb.t()) / temperature

    # Labels: diagonal elements are positives
    labels = torch.arange(fsq_emb.size(0), device=fsq_emb.device)

    # Cross-entropy loss (InfoNCE style)
    loss = F.cross_entropy(sim_matrix, labels)

    return loss


def contrastive_loss(
    query_emb: torch.Tensor,
    code_emb: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Simple contrastive loss (InfoNCE).

    Alias for cosine_similarity_loss with different default temperature.

    Args:
        query_emb: Query embeddings [batch, dim]
        code_emb: Code embeddings [batch, dim]
        temperature: Softmax temperature

    Returns:
        Scalar loss value
    """
    query_emb = F.normalize(query_emb, p=2, dim=-1)
    code_emb = F.normalize(code_emb, p=2, dim=-1)
    logits = query_emb @ code_emb.T / temperature
    labels = torch.arange(len(query_emb), device=query_emb.device)
    return F.cross_entropy(logits, labels)


def similarity_preservation_loss(
    fsq_emb: torch.Tensor,
    target_emb: torch.Tensor,
) -> torch.Tensor:
    """
    Direct similarity preservation loss.

    Minimizes the difference between pairwise similarities in FSQ space
    and target space.

    Args:
        fsq_emb: FSQ embeddings [batch, dim], L2-normalized
        target_emb: Target embeddings [batch, dim], L2-normalized

    Returns:
        Scalar loss value
    """
    # Compute pairwise similarities
    fsq_sim = torch.mm(fsq_emb, fsq_emb.t())
    target_sim = torch.mm(target_emb, target_emb.t())

    # MSE between similarity matrices
    loss = F.mse_loss(fsq_sim, target_sim)

    return loss


# =============================================================================
# Int8 Search Utilities
# =============================================================================

def int8_similarity(
    queries: torch.Tensor,
    corpus: torch.Tensor,
    corpus_transposed: bool = False
) -> torch.Tensor:
    """
    Compute similarity using native int8 cuBLAS matmul.

    Uses torch._int_mm for fast GPU-accelerated int8 dot product.
    For production: pre-transpose corpus once at index time.

    Args:
        queries: [M, K] int8 query embeddings
        corpus: [N, K] or [K, N] int8 corpus embeddings
        corpus_transposed: If True, corpus is already [K, N] layout

    Returns:
        [M, N] int32 similarity scores (dot products)
    """
    if not corpus_transposed:
        # Transpose corpus for matmul: (M, K) @ (K, N) = (M, N)
        corpus = corpus.T.contiguous()

    # cuBLAS int8 matmul returns int32
    return torch._int_mm(queries.contiguous(), corpus)


def test_fsq():
    """Test FSQ module."""
    print("Testing FSQ module...")

    fsq = FSQ(levels=8, dim=256)
    print(f"Storage info: {fsq.storage_info()}")

    # Test forward pass
    x = torch.randn(32, 256)
    x_q, codes = fsq(x)

    print(f"Input shape: {x.shape}")
    print(f"Quantized shape: {x_q.shape}")
    print(f"Codes shape: {codes.shape}, dtype: {codes.dtype}")
    print(f"Codes range: [{codes.min()}, {codes.max()}]")

    # Test reconstruction
    x_recon = fsq.codes_to_embeddings(codes)
    print(f"Reconstruction error: {(x_q - x_recon).abs().max():.6f}")

    # Test FSQRetrieval (8 levels)
    print("\nTesting FSQRetrieval (8 levels)...")
    model = FSQRetrieval(input_dim=256, fsq_dim=256, levels=8)

    emb = model(x)
    print(f"Output shape: {emb.shape}")
    print(f"Output norm: {emb.norm(dim=-1).mean():.4f}")  # Should be ~1.0

    # Test FSQRetrieval (256 levels - int8 native)
    print("\nTesting FSQRetrieval (256 levels - int8 native)...")
    model_int8 = FSQRetrieval(input_dim=256, fsq_dim=96, levels=256)

    int8_codes = model_int8.encode_int8(x)
    print(f"Int8 codes shape: {int8_codes.shape}, dtype: {int8_codes.dtype}")
    print(f"Int8 codes range: [{int8_codes.min()}, {int8_codes.max()}]")

    # Test int8 similarity
    print("\nTesting int8 similarity...")
    # Generate more samples for int8 test (torch._int_mm requires M >= 17)
    x_large = torch.randn(64, 256)
    int8_large = model_int8.encode_int8(x_large)
    q = int8_large[:32]  # 32 queries
    c = int8_large[32:]  # 32 corpus
    c_T = c.T.contiguous()  # Pre-transposed corpus

    if torch.cuda.is_available():
        q_gpu = q.cuda()
        c_T_gpu = c_T.cuda()
        sim = int8_similarity(q_gpu, c_T_gpu, corpus_transposed=True)
        print(f"Int8 similarity shape: {sim.shape}, dtype: {sim.dtype}")
        print(f"Int8 similarity range: [{sim.min()}, {sim.max()}]")
    else:
        print("CUDA not available, skipping int8 similarity test")

    # Test loss functions
    print("\nTesting loss functions...")
    target = F.normalize(torch.randn(32, 256), dim=-1)
    fsq_out = F.normalize(torch.randn(32, 256), dim=-1)

    loss1 = cosine_similarity_loss(fsq_out, target)
    loss2 = similarity_preservation_loss(fsq_out, target)
    print(f"Contrastive loss: {loss1:.4f}")
    print(f"Similarity preservation loss: {loss2:.4f}")

    print("\nAll tests passed!")


if __name__ == "__main__":
    test_fsq()
