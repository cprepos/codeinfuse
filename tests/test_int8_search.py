"""
Test int8 search: can we search directly on int8 codes without unpacking?

Key insight: FSQ outputs indices 0-7. Map to signed int8 {-7,-5,-3,-1,1,3,5,7}
and search with native int8 dot product.
"""

import torch
import numpy as np
import time
from pathlib import Path

# Load a trained model
from model import CodeT5PlusFSQ, load_tokenizer
from train import CodeRetrievalDataset, collate_fn, validate
from torch.utils.data import DataLoader


def fsq_to_int8(fsq_indices):
    """Convert FSQ indices (0-7) to signed int8 (-7 to 7, odd numbers)."""
    # 0 -> -7, 1 -> -5, 2 -> -3, 3 -> -1, 4 -> 1, 5 -> 3, 6 -> 5, 7 -> 7
    return (fsq_indices * 2 - 7).to(torch.int8)


def int8_to_float(int8_codes):
    """Convert signed int8 back to float for verification."""
    return int8_codes.float() / 7.0  # Normalize to [-1, 1]


def compute_rankings(scores):
    """Get rankings from similarity scores."""
    return torch.argsort(torch.argsort(-scores, dim=1), dim=1)


def test_ranking_preservation(model, dataloader, device, num_batches=5):
    """Test if int8 search preserves rankings vs float cosine."""

    model.eval()
    all_float_codes = []
    all_int8_codes = []

    print("Collecting embeddings...")
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break

            code_ids = batch["code_input_ids"].to(device)
            code_mask = batch["code_attention_mask"].to(device)

            out = model(code_ids, code_mask)

            # Get FSQ quantized (float) and indices
            fsq_emb = out["fsq_emb"]  # Normalized float
            fsq_indices = out["fsq_indices"]  # Raw indices 0-7

            # Convert to int8
            int8_codes = fsq_to_int8(fsq_indices)

            all_float_codes.append(fsq_emb.cpu())
            all_int8_codes.append(int8_codes.cpu())

    float_codes = torch.cat(all_float_codes, dim=0)
    int8_codes = torch.cat(all_int8_codes, dim=0)

    print(f"Collected {len(float_codes)} embeddings")
    print(f"Float shape: {float_codes.shape}, dtype: {float_codes.dtype}")
    print(f"Int8 shape: {int8_codes.shape}, dtype: {int8_codes.dtype}")
    print(f"Storage: Float={float_codes.numel() * 4} bytes, Int8={int8_codes.numel()} bytes")

    # Compute similarities
    print("\nComputing similarities...")

    # Float cosine (normalized, so dot = cosine)
    t0 = time.time()
    float_sims = float_codes @ float_codes.T
    float_time = time.time() - t0

    # Int8 dot product
    t0 = time.time()
    int8_sims = int8_codes.float() @ int8_codes.float().T  # PyTorch doesn't have native int8 matmul
    int8_time = time.time() - t0

    # Check ranking preservation
    print("\nChecking ranking preservation...")
    n_queries = min(100, len(float_codes))

    # Get top-10 for each query
    float_top10 = torch.topk(float_sims[:n_queries], k=10, dim=1).indices
    int8_top10 = torch.topk(int8_sims[:n_queries], k=10, dim=1).indices

    # Calculate recall@10 (how many of float's top-10 are in int8's top-10)
    recall_at_10 = []
    for i in range(n_queries):
        float_set = set(float_top10[i].tolist())
        int8_set = set(int8_top10[i].tolist())
        recall = len(float_set & int8_set) / 10.0
        recall_at_10.append(recall)

    avg_recall = np.mean(recall_at_10)

    # Check exact top-1 match
    float_top1 = float_sims[:n_queries].argmax(dim=1)
    int8_top1 = int8_sims[:n_queries].argmax(dim=1)
    top1_match = (float_top1 == int8_top1).float().mean().item()

    print(f"\nResults:")
    print(f"  Float cosine time: {float_time*1000:.2f}ms")
    print(f"  Int8 dot time: {int8_time*1000:.2f}ms")
    print(f"  Top-1 exact match: {top1_match*100:.1f}%")
    print(f"  Recall@10 (int8 vs float): {avg_recall*100:.1f}%")
    print(f"  Storage ratio: {float_codes.numel() * 4 / int8_codes.numel():.1f}x")

    return {
        "top1_match": top1_match,
        "recall_at_10": avg_recall,
        "float_time_ms": float_time * 1000,
        "int8_time_ms": int8_time * 1000,
        "storage_ratio": float_codes.numel() * 4 / int8_codes.numel(),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Try to load 128-dim model first, fall back to 256-dim
    checkpoint_paths = [
        "checkpoints/0.7.0-dim128/best_model.pt",
        "checkpoints/0.7.0/best_model.pt",
        "checkpoints/0.6.0/best_model.pt",
    ]

    checkpoint_path = None
    for p in checkpoint_paths:
        if Path(p).exists():
            checkpoint_path = p
            break

    if checkpoint_path is None:
        print("No checkpoint found!")
        return

    print(f"Loading checkpoint: {checkpoint_path}")

    # Determine dim from checkpoint name
    if "dim128" in checkpoint_path:
        fsq_dim = 128
    elif "dim64" in checkpoint_path:
        fsq_dim = 64
    else:
        fsq_dim = 256

    model = CodeT5PlusFSQ(
        model_name="Salesforce/codet5p-110m-embedding",
        fsq_levels=8,
        fsq_dim=fsq_dim,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Loaded model with fsq_dim={fsq_dim}")

    # Load data
    tokenizer = load_tokenizer("Salesforce/codet5p-110m-embedding")
    dataset = CodeRetrievalDataset(languages=["python"], max_samples_per_lang=5000)

    dataloader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer, max_length=256),
        num_workers=4,
    )

    results = test_ranking_preservation(model, dataloader, device)

    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    if results["top1_match"] > 0.99 and results["recall_at_10"] > 0.99:
        print("✓ Int8 search is EQUIVALENT to float search!")
        print(f"  Storage: {fsq_dim} bytes per vector ({results['storage_ratio']:.0f}x compression)")
        print("  No unpacking needed - direct int8 dot product works!")
    elif results["recall_at_10"] > 0.95:
        print("~ Int8 search is NEARLY equivalent to float search")
        print(f"  {results['recall_at_10']*100:.1f}% recall@10")
    else:
        print("✗ Int8 search differs from float search")
        print("  May need different approach")


if __name__ == "__main__":
    main()
