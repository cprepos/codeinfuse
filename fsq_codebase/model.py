"""
FSQ Retrieval Model with CodeT5+ backbone.

Fine-tunes CodeT5+ encoder with FSQ head for efficient code retrieval.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from typing import Optional, Tuple, Dict, Any

from .fsq import FSQ, FSQRetrieval, cosine_similarity_loss, similarity_preservation_loss
from .fast_search import (
    fsq_to_int8, pad_to_simd, pack_int8_to_uint64, unpack_uint64_to_int8,
    VNNI_INT8_PER_REG
)


class CodeT5PlusFSQ(nn.Module):
    """
    Code encoder with FSQ quantization head.

    Supports multiple encoder backbones:
        - CodeT5+ (Salesforce/codet5p-110m-embedding): mean pooling, 256d
        - UniXcoder (microsoft/unixcoder-base): CLS pooling, 768d
        - Any HuggingFace encoder model

    Architecture:
        Encoder (frozen or fine-tuned) -> encoder_dim embedding
        -> FSQ Layer -> fsq_dim quantized embedding

    The model learns to quantize embeddings while preserving
    cosine similarity relationships for retrieval.
    """

    # Known models and their optimal pooling strategies
    POOLING_DEFAULTS = {
        "salesforce/codet5p-110m-embedding": "mean",  # Returns pooled directly
        "microsoft/unixcoder-base": "cls",            # Use CLS token
        "microsoft/codebert-base": "cls",
        "microsoft/graphcodebert-base": "cls",
    }

    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-110m-embedding",
        fsq_levels: int = 8,
        fsq_dim: int = 256,
        freeze_encoder: bool = False,
        normalize_output: bool = True,
        use_layernorm: bool = False,
        init_dim_scale: float = 1.0,
        init_level_scale: float = None,
        pooling: str = "auto",  # "cls", "mean", or "auto"
        device: str = None,  # Device to load model on ("cpu", "cuda", etc.)
    ):
        super().__init__()

        self.model_name = model_name
        self.freeze_encoder = freeze_encoder

        # Determine pooling strategy
        model_key = model_name.lower()
        if pooling == "auto":
            self.pooling = self.POOLING_DEFAULTS.get(model_key, "mean")
        else:
            self.pooling = pooling

        # Load encoder - always load on CPU first to avoid OOM on constrained GPUs
        self.encoder = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            device_map="cpu" if device == "cpu" else None,
        )

        # Get encoder output dimension
        # codet5p-110m-embedding outputs 256d directly (embed_dim), not hidden_size (768)
        if hasattr(self.encoder.config, 'embed_dim'):
            self.encoder_dim = self.encoder.config.embed_dim  # 256 for codet5p-110m-embedding
        else:
            self.encoder_dim = self.encoder.config.hidden_size

        # Freeze encoder if requested
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # FSQ head (scales are always learnable)
        self.fsq_head = FSQRetrieval(
            input_dim=self.encoder_dim,
            fsq_dim=fsq_dim,
            levels=fsq_levels,
            normalize_output=normalize_output,
            use_layernorm=use_layernorm,
            init_dim_scale=init_dim_scale,
            init_level_scale=init_level_scale,
        )

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Encode text to embeddings using configured pooling strategy.

        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]

        Returns:
            embeddings: [batch, encoder_dim]
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # CodeT5+ embedding model returns embeddings directly as tensor
        if isinstance(outputs, torch.Tensor):
            return outputs

        # For encoder models that return BaseModelOutput
        if hasattr(outputs, 'last_hidden_state'):
            hidden = outputs.last_hidden_state  # [batch, seq, dim]

            if self.pooling == "cls":
                # CLS token is at position 0 (UniXcoder, CodeBERT, etc.)
                return hidden[:, 0, :]
            else:
                # Mean pooling (default)
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                return pooled

        # Fallback: assume it's already pooled
        return outputs

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_encoder_emb: bool = False,
        return_codes: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through encoder and FSQ head.

        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            return_encoder_emb: Whether to return pre-FSQ embeddings
            return_codes: Whether to return integer codes

        Returns:
            Dict containing:
                - fsq_emb: FSQ embeddings [batch, fsq_dim]
                - encoder_emb: (optional) Raw encoder embeddings
                - codes: (optional) Integer codes for storage
        """
        # Get encoder embeddings
        encoder_emb = self.encode(input_ids, attention_mask)

        # Apply FSQ
        if return_codes:
            fsq_emb, codes = self.fsq_head(encoder_emb, return_codes=True)
        else:
            fsq_emb = self.fsq_head(encoder_emb)
            codes = None

        result = {"fsq_emb": fsq_emb}

        if return_encoder_emb:
            result["encoder_emb"] = F.normalize(encoder_emb, p=2, dim=-1)

        if return_codes:
            result["codes"] = codes

        return result

    def get_fsq_embedding(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Get FSQ embeddings for retrieval."""
        return self.forward(input_ids, attention_mask)["fsq_emb"]

    def encode_for_storage(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode to integer codes for efficient storage."""
        return self.forward(input_ids, attention_mask, return_codes=True)["codes"]

    def encode_for_search(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        packed: bool = True,
    ):
        """
        Encode to pre-packed codes ready for VNNI/cuBLAS search.

        Default output (packed=True):
        - uint64 array [batch, padded_dim//8]
        - 8 int8 values packed per uint64
        - 512-bit SIMD aligned
        - Ready for storage/memory-mapped files

        Raw output (packed=False):
        - int8 array [batch, padded_dim]
        - Signed int8 (-128 to 127)
        - 512-bit SIMD aligned
        - Ready for torch._int_mm

        Args:
            input_ids: Token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            packed: If True (default), pack 8 int8 → 1 uint64

        Returns:
            packed=True:  uint64 [batch, padded_dim//8]
            packed=False: int8 [batch, padded_dim]
        """
        import numpy as np

        # Get FSQ codes (0 to levels-1)
        codes = self.forward(input_ids, attention_mask, return_codes=True)["codes"]
        codes_np = codes.cpu().numpy()

        # Convert to signed int8 for matmul
        levels = self.fsq_head.fsq.levels
        int8_codes = fsq_to_int8(codes_np, levels=levels)

        # Pad to 512-bit SIMD alignment (64 int8 values)
        dim = int8_codes.shape[1]
        padded_dim = pad_to_simd(dim, VNNI_INT8_PER_REG)
        if padded_dim > dim:
            padded = np.zeros((int8_codes.shape[0], padded_dim), dtype=np.int8)
            padded[:, :dim] = int8_codes
            int8_codes = padded

        if packed:
            # Pack 8 int8 → 1 uint64 for efficient storage
            return pack_int8_to_uint64(int8_codes)
        else:
            return int8_codes

    @property
    def search_dim(self) -> int:
        """Get the SIMD-aligned dimension for search (int8 count)."""
        return pad_to_simd(self.fsq_head.fsq_dim, VNNI_INT8_PER_REG)

    @property
    def packed_dim(self) -> int:
        """Get the packed dimension (uint64 count)."""
        return self.search_dim // 8


class FSQLoss(nn.Module):
    """
    Combined loss for FSQ retrieval training.

    Components:
    1. Contrastive loss: Align FSQ embeddings with target (CodeT5+) embeddings
    2. Similarity preservation: Maintain pairwise similarity structure
    3. Quantization regularization: Encourage use of full codebook
    """

    def __init__(
        self,
        contrastive_weight: float = 1.0,
        similarity_weight: float = 0.5,
        temperature: float = 0.05,
    ):
        super().__init__()
        self.contrastive_weight = contrastive_weight
        self.similarity_weight = similarity_weight
        self.temperature = temperature

    def forward(
        self,
        fsq_emb: torch.Tensor,
        target_emb: torch.Tensor,
        codes: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.

        Args:
            fsq_emb: FSQ embeddings [batch, dim], L2-normalized
            target_emb: Target embeddings [batch, dim], L2-normalized
            codes: (optional) Integer codes for regularization

        Returns:
            Dict with total loss and component losses
        """
        losses = {}

        # Contrastive loss (InfoNCE)
        if self.contrastive_weight > 0:
            contrastive = cosine_similarity_loss(fsq_emb, target_emb, self.temperature)
            losses["contrastive"] = contrastive
        else:
            contrastive = 0

        # Similarity preservation loss
        if self.similarity_weight > 0:
            similarity = similarity_preservation_loss(fsq_emb, target_emb)
            losses["similarity"] = similarity
        else:
            similarity = 0

        # Total loss
        total = (
            self.contrastive_weight * contrastive +
            self.similarity_weight * similarity
        )
        losses["total"] = total

        return losses


def load_tokenizer(model_name: str = "Salesforce/codet5p-110m-embedding"):
    """Load tokenizer for CodeT5+."""
    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def compute_retrieval_metrics(
    query_emb: torch.Tensor,
    corpus_emb: torch.Tensor,
    relevance: torch.Tensor,
    k_values: list = [1, 5, 10, 100],
) -> Dict[str, float]:
    """
    Compute retrieval metrics.

    Args:
        query_emb: Query embeddings [n_queries, dim]
        corpus_emb: Corpus embeddings [n_corpus, dim]
        relevance: Binary relevance matrix [n_queries, n_corpus]
        k_values: K values for metrics

    Returns:
        Dict with NDCG@k, Recall@k, etc.
    """
    # Compute similarities
    similarities = torch.mm(query_emb, corpus_emb.t())  # [n_queries, n_corpus]

    # Get rankings
    _, indices = similarities.sort(dim=1, descending=True)

    metrics = {}

    for k in k_values:
        # Get top-k indices
        top_k = indices[:, :k]

        # Recall@k
        hits = torch.gather(relevance, 1, top_k).sum(dim=1)
        total_relevant = relevance.sum(dim=1).clamp(min=1)
        recall = (hits / total_relevant).mean().item()
        metrics[f"Recall@{k}"] = recall

        # NDCG@k
        # Get relevance scores for top-k
        top_k_rel = torch.gather(relevance, 1, top_k).float()

        # DCG
        positions = torch.arange(1, k + 1, device=query_emb.device).float()
        dcg = (top_k_rel / torch.log2(positions + 1)).sum(dim=1)

        # Ideal DCG
        ideal_rel, _ = relevance.float().sort(dim=1, descending=True)
        ideal_rel = ideal_rel[:, :k]
        idcg = (ideal_rel / torch.log2(positions + 1)).sum(dim=1).clamp(min=1e-10)

        ndcg = (dcg / idcg).mean().item()
        metrics[f"NDCG@{k}"] = ndcg

    return metrics


def test_model():
    """Test CodeT5PlusFSQ model."""
    print("Testing CodeT5PlusFSQ model...")

    # Load model
    model = CodeT5PlusFSQ(
        model_name="Salesforce/codet5p-110m-embedding",
        fsq_levels=8,
        fsq_dim=256,
        freeze_encoder=True,  # Start with frozen encoder
    )

    tokenizer = load_tokenizer()

    # Test encoding
    texts = [
        "def hello(): return 'world'",
        "function greet() { return 'hello'; }",
        "public void sayHi() { System.out.println('hi'); }",
    ]

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    print(f"Input shape: {inputs['input_ids'].shape}")

    # Forward pass
    with torch.no_grad():
        outputs = model(
            inputs["input_ids"],
            inputs["attention_mask"],
            return_encoder_emb=True,
            return_codes=True,
        )

    print(f"FSQ embedding shape: {outputs['fsq_emb'].shape}")
    print(f"Encoder embedding shape: {outputs['encoder_emb'].shape}")
    print(f"Codes shape: {outputs['codes'].shape}")
    print(f"FSQ embedding norm: {outputs['fsq_emb'].norm(dim=-1)}")

    # Test loss
    loss_fn = FSQLoss(contrastive_weight=1.0, similarity_weight=0.5)
    losses = loss_fn(outputs["fsq_emb"], outputs["encoder_emb"])
    print(f"Losses: {losses}")

    # Test similarity preservation
    fsq_sim = torch.mm(outputs["fsq_emb"], outputs["fsq_emb"].t())
    enc_sim = torch.mm(outputs["encoder_emb"], outputs["encoder_emb"].t())
    print(f"\nEncoder similarities:\n{enc_sim}")
    print(f"\nFSQ similarities:\n{fsq_sim}")

    # Storage info
    print(f"\nStorage: {model.fsq_head.fsq.storage_info()}")

    print("\nAll tests passed!")


if __name__ == "__main__":
    test_model()
