"""
Quick test: 96 dims × 256 levels with different tanh_scale values.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW

from model import CodeT5PlusFSQ, load_tokenizer
from train import CodeRetrievalDataset, collate_fn, validate

EPOCHS = 2
BATCH_SIZE = 384
MAX_SAMPLES = 50000  # More samples for reliable results


def train_and_eval(dim, levels, scale, device):
    """Train and return MRR."""

    model = CodeT5PlusFSQ(
        model_name="Salesforce/codet5p-110m-embedding",
        fsq_levels=levels,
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
    metrics = validate(model, val_loader, device, levels=levels)
    return metrics["fsq_mrr"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dim = 96
    levels = 256
    scales = [16, 32, 64, 128]

    print(f"\nConfig: {dim} dims × {levels} levels = {dim} bytes (int8 native)")
    print(f"Testing tanh_scale: {scales}")
    print("=" * 60)

    results = {}
    for scale in scales:
        print(f"\nscale={scale}...", end=" ", flush=True)
        mrr = train_and_eval(dim, levels, scale, device)
        results[scale] = mrr
        print(f"MRR={mrr:.4f}")

    print("\n" + "=" * 60)
    print("RESULTS: 96 dims × 256 levels")
    print("=" * 60)

    best_scale = max(scales, key=lambda s: results[s])
    for scale in scales:
        marker = " <-- BEST" if scale == best_scale else ""
        print(f"  scale={scale}: MRR={results[scale]:.4f}{marker}")

    print(f"\nRecommendation: tanh_scale={best_scale}")
    print(f"Storage: {dim} bytes = {1024/dim:.1f}x compression")


if __name__ == "__main__":
    main()
