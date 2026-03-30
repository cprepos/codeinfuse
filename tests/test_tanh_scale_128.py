"""
Quick ablation: test tanh_scale=128 for 64-dim and 128-dim FSQ.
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
DIMS = [64, 128]
SCALES = [128]  # Test scale=128
EPOCHS = 2
BATCH_SIZE = 384
MAX_SAMPLES = 10000

def train_and_eval(dim, scale, device):
    """Train FSQ with given dim and tanh_scale, return MRR."""

    model = CodeT5PlusFSQ(
        model_name="Salesforce/codet5p-110m-embedding",
        fsq_levels=8,
        fsq_dim=dim,
        tanh_scale=scale,
    )

    for param in model.encoder.parameters():
        param.requires_grad = False

    model = model.to(device)

    tokenizer = load_tokenizer("Salesforce/codet5p-110m-embedding")
    dataset = CodeRetrievalDataset(
        languages=["python"],
        max_samples_per_lang=MAX_SAMPLES,
    )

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

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=0.01,
    )

    model.train()
    for epoch in range(EPOCHS):
        for batch in train_loader:
            query_ids = batch["query_input_ids"].to(device)
            query_mask = batch["query_attention_mask"].to(device)
            code_ids = batch["code_input_ids"].to(device)
            code_mask = batch["code_attention_mask"].to(device)

            query_out = model(query_ids, query_mask)
            code_out = model(code_ids, code_mask)

            query_emb = query_out["fsq_emb"]
            code_emb = code_out["fsq_emb"]

            sims = query_emb @ code_emb.t() / 0.05
            labels = torch.arange(len(query_emb), device=device)
            loss = F.cross_entropy(sims, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    metrics = validate(model, val_loader, device)
    return metrics["fsq_mrr"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Testing tanh_scale=128 for dims {DIMS}")

    results = {}

    for dim in DIMS:
        print(f"\n{'='*60}")
        print(f"Testing dim={dim}, scale=128")
        print(f"{'='*60}")

        mrr = train_and_eval(dim, 128, device)
        results[dim] = {"128": mrr}
        print(f"MRR={mrr:.4f}")

    # Summary
    print("\n" + "="*60)
    print("RESULTS: tanh_scale=128")
    print("="*60)
    print(f"Dim 64:  scale=128 -> MRR={results[64]['128']:.4f}  (vs scale=64: 0.8707)")
    print(f"Dim 128: scale=128 -> MRR={results[128]['128']:.4f}  (vs scale=32: 0.9761)")

    # Save
    with open("results/tanh_scale_128_ablation.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to results/tanh_scale_128_ablation.json")


if __name__ == "__main__":
    main()
