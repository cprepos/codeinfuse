"""
Mini-CoIR: Fast between-epoch validation with pre-embedded data.

Since encoder is frozen, we pre-compute encoder embeddings once.
During validation, only run FSQ head (tiny MLP) + search.

Speedup: ~100x faster than full re-encoding
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import json

from model import CodeT5PlusFSQ, load_tokenizer
from fast_search import FastInt8SearchPrepacked, fsq_to_int8, pad_to_simd, VNNI_INT8_PER_REG


def create_mini_coir(
    output_dir: str = "data/mini_coir",
    tasks: List[str] = None,
    max_queries: int = 1000,
    max_corpus: int = 10000,
    encoder_name: str = "Salesforce/codet5p-110m-embedding",
    batch_size: int = 32,
    device: str = "cuda",
):
    """
    Pre-embed a mini CoIR dataset for fast validation.

    Creates:
        - {task}.npz: Pre-computed encoder embeddings
        - {task}_meta.json: Query/corpus IDs and qrels
        - metadata.json: Overall info
    """
    from datasets import load_dataset

    if tasks is None:
        # Full 10-task CoIR leaderboard
        tasks = [
            "codetrans-dl",
            "stackoverflow-qa",
            "apps",
            "codefeedback-mt",
            "codefeedback-st",
            "codetrans-contest",
            "synthetic-text2sql",
            "cosqa",
            "codesearchnet",
            "codesearchnet-ccr",
        ]

    # Create encoder-specific output directory
    encoder_slug = encoder_name.replace("/", "_").replace("-", "_").lower()
    output_dir = Path(output_dir) / encoder_slug
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load encoder
    from transformers import AutoModel, AutoTokenizer
    print(f"Loading encoder: {encoder_name}")
    print(f"Output directory: {output_dir}")
    encoder = AutoModel.from_pretrained(encoder_name, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(encoder_name, trust_remote_code=True)

    # Handle device
    if device == "cuda" and not torch.cuda.is_available():
        print("  CUDA not available, using CPU")
        device = "cpu"
    encoder = encoder.to(device)
    encoder.eval()

    all_data = {}

    from coir import get_tasks

    for task_name in tasks:
        print(f"\n{'='*60}")
        print(f"Processing: {task_name}")
        print('='*60)

        try:
            # Use coir package to load tasks
            # Aggregate tasks like 'codesearchnet' expand to multiple sub-tasks
            task_data = get_tasks(tasks=[task_name])
        except Exception as e:
            print(f"  Failed to load {task_name}: {e}")
            continue

        # Process each returned sub-task (may be 1 or multiple for aggregate tasks)
        for actual_task_name, (corpus, queries, qrels_raw) in task_data.items():
            # Normalize task name for filesystem (lowercase, hyphens)
            safe_name = actual_task_name.lower().replace('_', '-')

            print(f"\n  Sub-task: {actual_task_name} -> {safe_name}")

            # Resume support: skip if embeddings already exist
            emb_path = output_dir / f"{safe_name}.npz"
            meta_path = output_dir / f"{safe_name}_meta.json"
            if emb_path.exists() and meta_path.exists():
                print(f"    Already exists - skipping")
                continue

            # Build qrels dict from raw qrels
            qrels_full = {}
            for qid, rels in qrels_raw.items():
                qrels_full[qid] = rels

            # Get all IDs from the coir dicts
            all_query_ids = list(queries.keys())
            all_corpus_ids = list(corpus.keys())
            corpus_id_set = set(all_corpus_ids)

            # Get query IDs that have qrels (these are the ones we care about)
            valid_query_ids = [qid for qid in all_query_ids if qid in qrels_full][:max_queries]
            valid_query_set = set(valid_query_ids)

            # Get corpus IDs that are relevant to our sampled queries
            relevant_corpus_ids = set()
            for qid in valid_query_ids:
                if qid in qrels_full:
                    for cid in qrels_full[qid].keys():
                        if cid in corpus_id_set:
                            relevant_corpus_ids.add(cid)

            # Add more corpus items to reach max_corpus
            valid_corpus_ids = list(relevant_corpus_ids)
            for cid in all_corpus_ids:
                if len(valid_corpus_ids) >= max_corpus:
                    break
                if cid not in relevant_corpus_ids:
                    valid_corpus_ids.append(cid)

            print(f"    Queries: {len(valid_query_ids)} (of {len(all_query_ids)}, {len(qrels_full)} have qrels)")
            print(f"    Corpus: {len(valid_corpus_ids)} (of {len(all_corpus_ids)}, {len(relevant_corpus_ids)} relevant)")

            # Get texts from coir dicts
            # queries: Dict[str, str] - maps qid -> text directly
            # corpus: Dict[str, Dict] - maps cid -> {"text": text, "title": title}
            query_ids = valid_query_ids
            corpus_ids = valid_corpus_ids[:max_corpus]
            query_texts = [queries[qid] for qid in query_ids]
            corpus_texts = [corpus[cid]["text"] for cid in corpus_ids]

            # Build qrels dict for sampled subset
            query_id_set = set(query_ids)
            corpus_id_set = set(corpus_ids)
            qrels = {}
            for qid in query_ids:
                if qid in qrels_full:
                    for cid, score in qrels_full[qid].items():
                        if cid in corpus_id_set:
                            if qid not in qrels:
                                qrels[qid] = {}
                            qrels[qid][cid] = score

            print(f"    Qrels: {len(qrels)} queries with relevance")

            # Encode queries
            print("    Encoding queries...")
            query_embs = encode_texts(encoder, tokenizer, query_texts, batch_size, device)

            # Encode corpus
            print("    Encoding corpus...")
            corpus_embs = encode_texts(encoder, tokenizer, corpus_texts, batch_size, device)

            print(f"    Query embs: {query_embs.shape}")
            print(f"    Corpus embs: {corpus_embs.shape}")

            # Save immediately after encoding (resume-friendly)
            np.savez_compressed(
                emb_path,
                query_embs=query_embs,
                corpus_embs=corpus_embs,
            )
            meta = {
                "query_ids": query_ids,
                "corpus_ids": corpus_ids,
                "qrels": qrels,
            }
            with open(meta_path, "w") as f:
                json.dump(meta, f)
            print(f"    Saved to {emb_path}")

    # Collect all completed tasks (scan all .npz files in output_dir)
    completed_tasks = []
    embedding_dim = 256
    for emb_path in output_dir.glob("*.npz"):
        if emb_path.name == "metadata.npz":
            continue
        task_name = emb_path.stem  # filename without extension
        meta_path = output_dir / f"{task_name}_meta.json"
        if meta_path.exists():
            completed_tasks.append(task_name)
            if embedding_dim == 256:  # Get actual dim from first existing file
                embs = np.load(emb_path)
                embedding_dim = embs["query_embs"].shape[1]
    completed_tasks.sort()  # Consistent ordering

    # Save overall metadata
    metadata = {
        "encoder": encoder_name,
        "tasks": completed_tasks,
        "max_queries": max_queries,
        "max_corpus": max_corpus,
        "embedding_dim": embedding_dim,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nMini-CoIR: {len(completed_tasks)} tasks ready")
    return output_dir


def encode_texts(
    encoder,
    tokenizer,
    texts: List[str],
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Encode texts to embeddings."""
    all_embs = []

    for i in tqdm(range(0, len(texts), batch_size), desc="  Encoding"):
        batch_texts = texts[i:i+batch_size]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = encoder(**inputs)
            if isinstance(outputs, torch.Tensor):
                embs = outputs
            else:
                embs = outputs.last_hidden_state[:, 0]  # CLS token

        all_embs.append(embs.cpu().numpy())

    return np.vstack(all_embs).astype(np.float32)


class MiniCoIR:
    """Fast validation using pre-embedded mini-CoIR."""

    def __init__(
        self,
        data_dir: str = "data/mini_coir",
        encoder_name: str = "Salesforce/codet5p-110m-embedding",
    ):
        # Build encoder-specific path
        encoder_slug = encoder_name.replace("/", "_").replace("-", "_").lower()
        self.data_dir = Path(data_dir) / encoder_slug
        self.encoder_name = encoder_name

        # Load metadata
        with open(self.data_dir / "metadata.json") as f:
            self.metadata = json.load(f)

        self.tasks = self.metadata["tasks"]
        self.embedding_dim = self.metadata["embedding_dim"]

        # Load all task data
        self.task_data = {}
        for task in self.tasks:
            emb_path = self.data_dir / f"{task}.npz"
            meta_path = self.data_dir / f"{task}_meta.json"

            if emb_path.exists() and meta_path.exists():
                embs = np.load(emb_path)
                with open(meta_path) as f:
                    meta = json.load(f)

                self.task_data[task] = {
                    "query_embs": embs["query_embs"],
                    "corpus_embs": embs["corpus_embs"],
                    "query_ids": meta["query_ids"],
                    "corpus_ids": meta["corpus_ids"],
                    "qrels": meta["qrels"],
                }

        print(f"Loaded mini-CoIR ({encoder_name}): {len(self.task_data)} tasks")
        for task, data in self.task_data.items():
            print(f"  {task}: {len(data['query_ids'])} queries, {len(data['corpus_ids'])} corpus")

    def validate(
        self,
        fsq_head,  # Just the FSQ head, not full model
        device: str = "cuda",
        use_int8: bool = True,
    ) -> Dict[str, float]:
        """
        Run validation with FSQ head on pre-embedded data.

        Args:
            fsq_head: FSQRetrieval module (or full model, will extract head)
            device: Device for FSQ head computation
            use_int8: Use int8 search (faster)

        Returns:
            Dict with per-task and average metrics
        """
        # Extract FSQ head if full model passed
        if hasattr(fsq_head, 'fsq_head'):
            fsq_head = fsq_head.fsq_head

        fsq_head = fsq_head.to(device)
        fsq_head.eval()

        results = {}

        for task, data in self.task_data.items():
            query_embs = torch.from_numpy(data["query_embs"]).to(device)
            corpus_embs = torch.from_numpy(data["corpus_embs"]).to(device)

            with torch.no_grad():
                # Run FSQ head on pre-computed encoder embeddings
                query_fsq, query_codes = fsq_head(query_embs, return_codes=True)
                corpus_fsq, corpus_codes = fsq_head(corpus_embs, return_codes=True)

            if use_int8:
                # Use fast int8 search
                levels = fsq_head.fsq.levels
                query_int8 = fsq_to_int8(query_codes.cpu().numpy(), levels)
                corpus_int8 = fsq_to_int8(corpus_codes.cpu().numpy(), levels)

                # Pad to SIMD alignment
                dim = query_int8.shape[1]
                padded_dim = pad_to_simd(dim, VNNI_INT8_PER_REG)
                if padded_dim > dim:
                    q_padded = np.zeros((query_int8.shape[0], padded_dim), dtype=np.int8)
                    q_padded[:, :dim] = query_int8
                    query_int8 = q_padded

                    c_padded = np.zeros((corpus_int8.shape[0], padded_dim), dtype=np.int8)
                    c_padded[:, :dim] = corpus_int8
                    corpus_int8 = c_padded

                # Search
                searcher = FastInt8SearchPrepacked(corpus_int8, device="cpu")
                scores, indices = searcher.search(query_int8, k=100)

                # Convert indices to rankings for metrics
                rankings = []
                for i, idx_row in enumerate(indices):
                    rankings.append([data["corpus_ids"][j] for j in idx_row])
            else:
                # Float cosine similarity
                sims = torch.mm(query_fsq, corpus_fsq.t())
                _, indices = sims.topk(100, dim=1)
                indices = indices.cpu().numpy()

                rankings = []
                for i, idx_row in enumerate(indices):
                    rankings.append([data["corpus_ids"][j] for j in idx_row])

            # Compute metrics
            metrics = compute_metrics(
                rankings,
                data["query_ids"],
                data["qrels"],
            )

            results[task] = metrics

        # Average across tasks
        all_ndcg = [r["ndcg@10"] for r in results.values()]
        all_mrr = [r["mrr"] for r in results.values()]

        results["avg_ndcg@10"] = np.mean(all_ndcg)
        results["avg_mrr"] = np.mean(all_mrr)

        return results


def compute_metrics(
    rankings: List[List[str]],
    query_ids: List[str],
    qrels: Dict[str, Dict[str, int]],
) -> Dict[str, float]:
    """Compute retrieval metrics."""
    ndcg_scores = []
    mrr_scores = []
    recall_10 = []

    for qid, ranking in zip(query_ids, rankings):
        if qid not in qrels:
            continue

        relevant = qrels[qid]

        # MRR
        for i, doc_id in enumerate(ranking):
            if doc_id in relevant:
                mrr_scores.append(1.0 / (i + 1))
                break
        else:
            mrr_scores.append(0.0)

        # NDCG@10
        dcg = 0.0
        for i, doc_id in enumerate(ranking[:10]):
            if doc_id in relevant:
                dcg += relevant[doc_id] / np.log2(i + 2)

        # Ideal DCG
        ideal_rels = sorted(relevant.values(), reverse=True)[:10]
        idcg = sum(r / np.log2(i + 2) for i, r in enumerate(ideal_rels))

        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)

        # Recall@10
        hits = sum(1 for doc_id in ranking[:10] if doc_id in relevant)
        recall_10.append(hits / len(relevant) if relevant else 0.0)

    return {
        "ndcg@10": np.mean(ndcg_scores) if ndcg_scores else 0.0,
        "mrr": np.mean(mrr_scores) if mrr_scores else 0.0,
        "recall@10": np.mean(recall_10) if recall_10 else 0.0,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true", help="Create mini-CoIR dataset")
    parser.add_argument("--validate", type=str, help="Validate checkpoint")
    parser.add_argument("--output-dir", default="data/mini_coir", help="Output directory")
    parser.add_argument("--output-json", type=str, help="Output results to JSON file")
    parser.add_argument("--epoch", type=int, default=0, help="Epoch number for results")
    parser.add_argument("--step", type=int, default=0, help="Step number for results")
    parser.add_argument("--max-queries", type=int, default=500)
    parser.add_argument("--max-corpus", type=int, default=5000)
    parser.add_argument("--fsq-levels", type=int, default=256)
    parser.add_argument("--fsq-dim", type=int, default=256)
    parser.add_argument("--device", default="cuda", help="Device for FSQ head (cuda or cpu)")
    parser.add_argument("--encoder", default="Salesforce/codet5p-110m-embedding", help="Encoder model name")
    parser.add_argument("--pooling", default="mean", choices=["mean", "cls"], help="Pooling type")
    parser.add_argument("--tasks", type=str, nargs="+", help="Specific tasks to process (for parallel runs)")
    args = parser.parse_args()

    if args.create:
        create_mini_coir(
            output_dir=args.output_dir,
            tasks=args.tasks,
            max_queries=args.max_queries,
            max_corpus=args.max_corpus,
            encoder_name=args.encoder,
            device=args.device,
        )

    if args.validate:
        # Load mini-CoIR with specified encoder
        mini_coir = MiniCoIR(args.output_dir, encoder_name=args.encoder)

        # Load model with specified encoder/pooling
        model = CodeT5PlusFSQ(
            model_name=args.encoder,
            pooling=args.pooling,
            fsq_levels=args.fsq_levels,
            fsq_dim=args.fsq_dim,
            freeze_encoder=True,
        )

        checkpoint = torch.load(args.validate, map_location="cpu")
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        # Load with strict=False for compatibility
        model.load_state_dict(state_dict, strict=False)

        # Validate (use GPU for FSQ head - fast since embeddings are pre-computed)
        device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
        results = mini_coir.validate(model, device=device, use_int8=True)

        # Add metadata
        results["epoch"] = args.epoch
        results["step"] = args.step
        results["checkpoint"] = args.validate
        results["num_tasks"] = len([k for k in results.keys() if isinstance(results.get(k), dict)])

        # Output JSON if requested
        if args.output_json:
            with open(args.output_json, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to {args.output_json}")

        # Always print summary
        print("\n" + "="*60)
        print(f"Mini-CoIR Results (Epoch {args.epoch}, Step {args.step})")
        print("="*60)
        for task, metrics in results.items():
            if isinstance(metrics, dict):
                print(f"{task}: NDCG@10={metrics['ndcg@10']:.4f}, MRR={metrics['mrr']:.4f}")
        print(f"\nAvg NDCG@10: {results.get('avg_ndcg@10', 0):.4f}")
        print(f"Avg MRR: {results.get('avg_mrr', 0):.4f}")
