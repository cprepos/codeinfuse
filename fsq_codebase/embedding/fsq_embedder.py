"""
FSQ Embedder for codebase indexing.

Wraps the trained FSQ model for efficient embedding generation.
Outputs SIMD-aligned int8 codes ready for fast search.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoTokenizer

from ..model import CodeT5PlusFSQ
from ..fast_search import FastInt8SearchPrepacked


class FSQEmbedder:
    """
    FSQ embedding generator for code entities.

    Loads a trained FSQ model and provides batch encoding functionality.
    Outputs int8 embeddings ready for cosine similarity search.
    """

    # Bundled weights directory (relative to this file)
    WEIGHTS_DIR = Path(__file__).parent.parent / "weights"

    @classmethod
    def from_bundled(
        cls,
        model_name: str = "codet5plus-96d",
        device: str = "auto",
        max_length: int = 512,
    ) -> "FSQEmbedder":
        """
        Load from bundled weights (no checkpoint directory needed).

        Args:
            model_name: Bundled model name (e.g., "codet5plus-96d", "unixcoder-96d")
            device: Device to use ("auto", "cuda", "cpu")
            max_length: Maximum token length

        Returns:
            FSQEmbedder instance
        """
        weights_dir = cls.WEIGHTS_DIR
        if not weights_dir.exists():
            raise FileNotFoundError(
                f"Bundled weights not found at {weights_dir}. "
                "Run `python -m fsq_codebase.build_package --default` to create them."
            )

        manifest_path = weights_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest.json in {weights_dir}")

        with open(manifest_path) as f:
            manifest = json.load(f)

        if model_name not in manifest["models"]:
            available = list(manifest["models"].keys())
            raise ValueError(f"Model '{model_name}' not found. Available: {available}")

        model_info = manifest["models"][model_name]
        weights_path = weights_dir / model_info["weights"]
        config_path = weights_dir / model_info["config"]

        return cls._from_bundled_files(weights_path, config_path, device, max_length)

    @classmethod
    def _from_bundled_files(
        cls,
        weights_path: Path,
        config_path: Path,
        device: str,
        max_length: int,
    ) -> "FSQEmbedder":
        """Load from explicit bundled weight/config paths."""
        instance = object.__new__(cls)
        instance.checkpoint_path = None
        instance.max_length = max_length

        # Determine device
        if device == "auto":
            if torch.cuda.is_available():
                instance.device = "cuda"
            elif torch.backends.mps.is_available():
                instance.device = "mps"
            else:
                instance.device = "cpu"
        elif device == "rocm":
            instance.device = "cuda"
        else:
            instance.device = device

        # Load config
        with open(config_path) as f:
            instance.config = json.load(f)

        # Load model (encoder downloads from HuggingFace automatically)
        instance.model = CodeT5PlusFSQ(
            model_name=instance.config["encoder"],
            fsq_levels=instance.config.get("fsq_levels", 256),
            fsq_dim=instance.config.get("fsq_dim", 96),
            freeze_encoder=True,
            use_layernorm=instance.config.get("use_layernorm", False),
            pooling=instance.config.get("pooling", "auto"),
            device=instance.device,
        )

        # Load FSQ head weights only
        fsq_head_state = torch.load(weights_path, map_location="cpu", weights_only=True)
        instance.model.load_state_dict(fsq_head_state, strict=False)

        instance.model.to(instance.device)
        instance.model.eval()

        # Load tokenizer
        instance.tokenizer = AutoTokenizer.from_pretrained(
            instance.config["encoder"], trust_remote_code=True
        )

        instance.dim = instance.config.get("fsq_dim", 96)
        instance.levels = instance.config.get("fsq_levels", 256)

        return instance

    @classmethod
    def list_bundled(cls) -> list[str]:
        """List available bundled models."""
        manifest_path = cls.WEIGHTS_DIR / "manifest.json"
        if not manifest_path.exists():
            return []
        with open(manifest_path) as f:
            manifest = json.load(f)
        return list(manifest.get("models", {}).keys())

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "auto",
        max_length: int = 512,
    ):
        """
        Initialize the embedder.

        Args:
            checkpoint_path: Path to trained checkpoint directory
            device: Device to use ("auto", "cuda", "cpu")
            max_length: Maximum token length
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.max_length = max_length

        # Determine device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        elif device == "rocm":
            # ROCm uses cuda device string in PyTorch
            self.device = "cuda"
        else:
            self.device = device

        # Load config
        config_path = self.checkpoint_path / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                self.config = json.load(f)
        else:
            # Use defaults
            self.config = {
                "encoder": "Salesforce/codet5p-110m-embedding",
                "fsq_levels": 256,
                "fsq_dim": 96,
            }

        # Load model - pass device to avoid auto-CUDA loading
        self.model = CodeT5PlusFSQ(
            model_name=self.config.get("encoder", "Salesforce/codet5p-110m-embedding"),
            fsq_levels=self.config.get("fsq_levels", 256),
            fsq_dim=self.config.get("fsq_dim", 96),
            freeze_encoder=True,
            use_layernorm=self.config.get("use_layernorm", False),
            pooling=self.config.get("pooling", "auto"),
            device=self.device,
        )

        # Load weights - try common checkpoint names in order of preference
        model_path = None
        for name in ["best_model.pt", "best.pt", "recovery.pt", "model_epoch_1.pt"]:
            candidate = self.checkpoint_path / name
            if candidate.exists():
                model_path = candidate
                break

        if model_path is None:
            # Try to find any .pt file
            pt_files = list(self.checkpoint_path.glob("*.pt"))
            if pt_files:
                model_path = pt_files[0]

        if model_path is not None and model_path.exists():
            state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
            if "model_state_dict" in state_dict:
                self.model.load_state_dict(state_dict["model_state_dict"])
            else:
                self.model.load_state_dict(state_dict)
        else:
            raise FileNotFoundError(f"No checkpoint found in {self.checkpoint_path}")

        self.model.to(self.device)
        self.model.eval()

        # Load tokenizer
        encoder_name = self.config.get("encoder", "Salesforce/codet5p-110m-embedding")
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name, trust_remote_code=True)

        # Get dimensions
        self.dim = self.config.get("fsq_dim", 96)
        self.levels = self.config.get("fsq_levels", 256)

    @torch.no_grad()
    def encode(
        self,
        texts: list[str] | str,
        batch_size: int = 128,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode texts to SIMD-aligned int8 embeddings.

        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar

        Returns:
            int8 embeddings [n_texts, dim] - SIMD aligned for fast search
        """
        if isinstance(texts, str):
            texts = [texts]

        all_codes = []

        # Process in batches
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, desc="Encoding")
            except ImportError:
                pass

        for i in iterator:
            batch_texts = texts[i : i + batch_size]

            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = inputs["input_ids"].to(self.device, non_blocking=True)
            attention_mask = inputs["attention_mask"].to(self.device, non_blocking=True)

            # Get SIMD-aligned int8 codes ready for fast search
            codes = self.model.encode_for_search(input_ids, attention_mask, packed=False)
            all_codes.append(codes)

        return np.vstack(all_codes)

    @torch.no_grad()
    def encode_float(
        self,
        texts: list[str] | str,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Encode texts to float32 embeddings (for compatibility).

        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding

        Returns:
            float32 embeddings [n_texts, dim], L2 normalized
        """
        if isinstance(texts, str):
            texts = [texts]

        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            outputs = self.model(inputs["input_ids"], inputs["attention_mask"])
            embeddings = outputs["fsq_emb"].cpu().numpy()
            all_embeddings.append(embeddings)

        return np.concatenate(all_embeddings, axis=0)

    def top_k(
        self,
        query_emb: np.ndarray,
        corpus_emb: np.ndarray,
        k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Find top-k most similar corpus items using fast int8 search.

        Args:
            query_emb: Query embeddings [n_queries, dim] int8
            corpus_emb: Corpus embeddings [n_corpus, dim] int8
            k: Number of results per query

        Returns:
            (indices, scores) where:
                indices: [n_queries, k] indices into corpus
                scores: [n_queries, k] similarity scores
        """
        searcher = FastInt8SearchPrepacked(corpus_emb, device=self.device)
        scores, indices = searcher.search(query_emb, k=k)
        return indices, scores
