"""
Quick ablation: find optimal tanh_scale for different FSQ dimensions.
Trains for 2 epochs each and measures MRR.
"""

import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import json

from model import CodeT5PlusFSQ, load_tokenizer
from train import CodeRetrievalDataset, collate_fn, validate

# Config
DIMS = [64, 128]  # 256 already tested with scale=32
SCALES = [8, 16, 32, 64]
EPOCHS = 2
BATCH_SIZE = 384
MAX_SAMPLES = 10000  # Quick test

def train_and_eval(dim, scale, device):
    """Train FSQ with given dim and tanh_scale, return MRR."""

    # Create model
    model = CodeT5PlusFSQ(
        model_name="Salesforce/codet5p-110m-embedding",
        fsq_levels=8,
        fsq_dim=dim,
        tanh_scale=scale,
    )

    # Freeze encoder
    for param in model.encoder.parameters():
        param.requires_grad = False

    model = model.to(device)

    # Load data
    tokenizer = load_tokenizer("Salesforce/codet5p-110m-embedding")
    dataset = CodeRetrievalDataset(
        languages=["python"],
        max_samples_per_lang=MAX_SAMPLES,
    )

    # Split
    train_size = int(0.9 * len(dataset))
    train_data, val_data = torch.utils.data.random_split(
        dataset, [train_size, len(dataset) - train_size]
    )

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer, max_length=256),
        num_workers=4,
    )

    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        collate_fn=lambda b: collate_fn(b, tokenizer, max_length=256),
        num_workers=4,
    )

    # Optimizer
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=0.01,
    )

    # Train
    model.train()
    for epoch in range(EPOCHS):
        for batch in train_loader:
            query_ids = batch["query_input_ids"].to(device)
            query_mask = batch["query_attention_mask"].to(device)
            code_ids = batch["code_input_ids"].to(device)
            code_mask = batch["code_attention_mask"].to(device)

            # Forward
            query_out = model(query_ids, query_mask)
            code_out = model(code_ids, code_mask)

            query_emb = query_out["fsq_emb"]
            code_emb = code_out["fsq_emb"]

            # Contrastive loss
            sims = query_emb @ code_emb.t() / 0.05
            labels = torch.arange(len(query_emb), device=device)
            loss = F.cross_entropy(sims, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Validate
    model.eval()
    metrics = validate(model, val_loader, device)

    return metrics["fsq_mrr"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results = {}

    for dim in DIMS:
        results[dim] = {}
        print(f"\n{'='*60}")
        print(f"Testing dim={dim}")
        print(f"{'='*60}")

        for scale in SCALES:
            print(f"\n  scale={scale}...", end=" ", flush=True)
            mrr = train_and_eval(dim, scale, device)
            results[dim][scale] = mrr
            print(f"MRR={mrr:.4f}")

    # Summary
    print("\n" + "="*60)
    print("RESULTS: Optimal tanh_scale by dimension")
    print("="*60)
    print(f"{'Dim':<8} {'Scale 8':<12} {'Scale 16':<12} {'Scale 32':<12} {'Scale 64':<12} {'Best'}")
    print("-"*60)

    for dim in DIMS:
        row = [f"{results[dim][s]:.4f}" for s in SCALES]
        best_scale = max(SCALES, key=lambda s: results[dim][s])
        best_mrr = results[dim][best_scale]
        print(f"{dim:<8} {row[0]:<12} {row[1]:<12} {row[2]:<12} {row[3]:<12} scale={best_scale} ({best_mrr:.4f})")

    # Add 256 reference
    print(f"{'256':<8} {'(not tested)':<12} {'(not tested)':<12} {'0.975*':<12} {'(not tested)':<12} scale=32 (baseline)")

    # Save
    with open("results/tanh_scale_ablation.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to results/tanh_scale_ablation.json")


if __name__ == "__main__":
    main()
