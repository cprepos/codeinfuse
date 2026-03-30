"""
CoIR Benchmark Evaluation for FSQ Retrieval.

Evaluates trained FSQ model on CodeSearchNet retrieval benchmark.
Optimized for GPU with vectorized operations.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# CoIR evaluation
from coir import COIR, get_tasks
from beir.retrieval.evaluation import EvaluateRetrieval

from model import CodeT5PlusFSQ, load_tokenizer
from fast_search import FastInt8SearchPrepacked, fsq_to_int8


def get_device(requested: str = "auto") -> torch.device:
    """Get best available device: CUDA/ROCm > MPS (Metal) > CPU."""
    if requested != "auto":
        return torch.device(requested)
    # CUDA (NVIDIA) or ROCm (AMD) - both use torch.cuda
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS (Apple Metal)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FSQModel:
    """FSQ model wrapper for CoIR evaluation with int8 search."""

    def __init__(
        self,
        checkpoint_path: str,
        model_name: str = "Salesforce/codet5p-110m-embedding",
        fsq_levels: int = 256,
        fsq_dim: int = 256,
        device: str = "auto",
        batch_size: int = 128,  # Larger batch for faster encoding
        max_length: int = 512,
    ):
        self.device = get_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.fsq_levels = fsq_levels

        # Load tokenizer
        self.tokenizer = load_tokenizer(model_name)

        # Load model
        self.model = CodeT5PlusFSQ(
            model_name=model_name,
            fsq_levels=fsq_levels,
            fsq_dim=fsq_dim,
        )

        # Load checkpoint
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location=self.device)
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            self.model.load_state_dict(state_dict, strict=False)
            print(f"Loaded checkpoint from {checkpoint_path}")

        self.model = self.model.to(self.device)
        self.model.eval()

        # Enable torch.compile for faster inference if available
        if hasattr(torch, 'compile') and self.device.type == 'cuda':
            try:
                self.model = torch.compile(self.model, mode='reduce-overhead')
                print("Enabled torch.compile for faster inference")
            except Exception:
                pass  # torch.compile not supported on this setup

    def encode_int8(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
        **kwargs,  # Accept extra args from COIR (show_progress_bar, etc.)
    ) -> np.ndarray:
        """Encode texts to int8 codes for fast search (VNNI/cuBLAS)."""
        batch_size = batch_size or self.batch_size
        all_codes = []

        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding")

        with torch.no_grad():
            for i in iterator:
                batch_texts = texts[i:i + batch_size]

                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                input_ids = inputs["input_ids"].to(self.device, non_blocking=True)
                attention_mask = inputs["attention_mask"].to(self.device, non_blocking=True)

                # Get SIMD-aligned int8 codes
                codes = self.model.encode_for_search(input_ids, attention_mask, packed=False)
                all_codes.append(codes)

        return np.vstack(all_codes)

    def encode_queries(self, queries: List[str], **kwargs) -> np.ndarray:
        """Encode queries to int8."""
        return self.encode_int8(queries, **kwargs)

    def encode_corpus(self, corpus: List[Dict], **kwargs) -> np.ndarray:
        """Encode corpus to int8."""
        texts = [
            f"{doc.get('title', '')} {doc.get('text', '')}".strip()
            for doc in corpus
        ]
        return self.encode_int8(texts, **kwargs)


class CodeT5PBaseline:
    """CodeT5+ baseline for comparison."""

    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-110m-embedding",
        device: str = "cuda",
        batch_size: int = 32,
        max_length: int = 512,
    ):
        from transformers import AutoModel

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length

        self.tokenizer = load_tokenizer(model_name)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model = self.model.to(self.device)
        self.model.eval()

    def encode(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        show_progress: bool = True,
    ) -> torch.Tensor:
        batch_size = batch_size or self.batch_size
        all_embeddings = []

        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding (baseline)")

        with torch.no_grad():
            for i in iterator:
                batch_texts = texts[i:i + batch_size]

                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )

                input_ids = inputs["input_ids"].to(self.device)
                attention_mask = inputs["attention_mask"].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

                # Handle different model output types
                if hasattr(outputs, 'last_hidden_state'):
                    # Standard HF models - need pooling
                    hidden = outputs.last_hidden_state
                    mask = attention_mask.unsqueeze(-1).float()
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                else:
                    # Embedding models (CodeT5+, etc) - already pooled
                    pooled = outputs
                pooled = F.normalize(pooled, p=2, dim=-1)

                all_embeddings.append(pooled.cpu())

        return torch.cat(all_embeddings, dim=0)

    def encode_queries(self, queries: List[str], **kwargs) -> torch.Tensor:
        return self.encode(queries, **kwargs)

    def encode_corpus(self, corpus: List[Dict], **kwargs) -> torch.Tensor:
        texts = []
        for doc in corpus:
            title = doc.get("title", "")
            text = doc.get("text", "")
            combined = f"{title} {text}".strip() if title else text
            texts.append(combined)
        return self.encode(texts, **kwargs)


def run_official_coir_eval(
    model,
    task_names: List[str],
    output_dir: Path,
    batch_size: int = 128,
) -> Dict:
    """
    Run official COIR evaluation using the COIR class.

    This is the leaderboard-compatible evaluation method.
    """
    print(f"\n{'='*60}")
    print(f"Official CoIR Evaluation")
    print(f"Tasks: {task_names}")
    print(f"{'='*60}")

    # Get all tasks
    tasks = get_tasks(tasks=task_names)
    print(f"Loaded {len(tasks)} tasks")

    # Create COIR evaluator
    evaluation = COIR(tasks=tasks, batch_size=batch_size)

    # Run evaluation
    output_dir.mkdir(parents=True, exist_ok=True)
    results = evaluation.run(model, output_folder=str(output_dir))

    return results


def evaluate_single_task(
    model,
    actual_task_name: str,
    corpus: Dict,
    queries: Dict,
    qrels: Dict,
    output_dir: Path,
    model_name: str,
) -> Dict:
    """
    Evaluate model on a single CoIR sub-task.

    Int8 search only. Supports:
    - CUDA (NVIDIA) with cuBLAS int8
    - ROCm (AMD) with rocBLAS int8
    - CPU with VNNI/AVX-512 int8
    """
    import time

    print(f"\n{'='*60}")
    print(f"Evaluating {model_name} on {actual_task_name}")
    print(f"{'='*60}")

    print(f"Queries: {len(queries)}")
    print(f"Corpus: {len(corpus)}")

    device = model.device if hasattr(model, 'device') else get_device()
    print(f"Device: {device} (int8 search)")

    # Prepare texts
    query_texts = [queries[qid] for qid in queries]
    query_ids = list(queries.keys())
    corpus_list = [{"_id": cid, **corpus[cid]} for cid in corpus]
    corpus_ids = list(corpus.keys())
    corpus_ids_np = np.array(corpus_ids)  # For vectorized indexing

    t0 = time.perf_counter()

    # Int8 encoding
    query_codes = model.encode_int8(query_texts)
    corpus_texts = [
        f"{doc.get('title', '')} {doc.get('text', '')}".strip()
        for doc in corpus_list
    ]
    corpus_codes = model.encode_int8(corpus_texts)

    encode_time = time.perf_counter() - t0
    print(f"Encoding time: {encode_time:.2f}s")

    # Build prepacked searcher (keeps corpus on GPU/CPU with SIMD)
    searcher = FastInt8SearchPrepacked(corpus_codes, device=str(device))

    # Int8 search
    t1 = time.perf_counter()
    k = min(1000, len(corpus_ids))
    scores_np, indices_np = searcher.search(query_codes, k=k, batch_size=2048)
    search_time = time.perf_counter() - t1
    print(f"Search time: {search_time:.2f}s ({len(query_ids)/search_time:.0f} queries/sec)")

    # Vectorized result building (no Python loops!)
    print("Building results...")
    t2 = time.perf_counter()
    results = {}

    # Convert to dict format required by BEIR evaluator
    # Use numpy vectorized operations instead of Python loops
    for i, qid in enumerate(query_ids):
        # Vectorized: get all corpus IDs and scores for this query at once
        result_cids = corpus_ids_np[indices_np[i]]
        result_scores = scores_np[i]
        # Dict comprehension is faster than loop assignment
        results[qid] = dict(zip(result_cids.tolist(), result_scores.tolist()))

    build_time = time.perf_counter() - t2
    print(f"Result building: {build_time:.2f}s")

    # Evaluate - returns (ndcg, map, recall, precision) tuple
    evaluator = EvaluateRetrieval()
    ndcg, _map, recall, precision = evaluator.evaluate(qrels, results, [1, 3, 5, 10, 100, 1000])

    # Combine into metrics dict
    metrics = {
        "NDCG": ndcg,
        "MAP": _map,
        "Recall": recall,
        "Precision": precision,
    }

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = actual_task_name.lower().replace('_', '-')
    result_file = output_dir / f"{safe_name}.json"
    with open(result_file, "w") as f:
        json.dump({"metrics": metrics}, f, indent=4)

    total_time = time.perf_counter() - t0
    print(f"\nResults for {actual_task_name}:")
    print(f"  NDCG@10: {ndcg.get('NDCG@10', 0):.5f}")
    print(f"  Recall@10: {recall.get('Recall@10', 0):.5f}")
    print(f"  Total time: {total_time:.2f}s")

    return metrics


def evaluate_model(
    model,
    task_name: str,
    output_dir: Path,
    model_name: str,
) -> Dict:
    """Evaluate model on a CoIR task (handles aggregate tasks like codesearchnet).

    For aggregate tasks (codesearchnet, codesearchnet-ccr), evaluates all sub-tasks
    and returns averaged metrics.
    """
    # Load task - get_tasks may return multiple sub-tasks for aggregate tasks
    tasks = get_tasks(tasks=[task_name])

    # Evaluate each sub-task
    all_metrics = {}
    for actual_task_name, (corpus, queries, qrels) in tasks.items():
        metrics = evaluate_single_task(
            model, actual_task_name, corpus, queries, qrels, output_dir, model_name
        )
        all_metrics[actual_task_name] = metrics

    # If single task, return its metrics directly
    if len(all_metrics) == 1:
        return list(all_metrics.values())[0]

    # For aggregate tasks, average the metrics
    avg_metrics = {"NDCG": {}, "MAP": {}, "Recall": {}, "Precision": {}}
    metric_keys = ["NDCG@10", "Recall@10"]  # Key metrics to average

    for key in metric_keys:
        metric_type = key.split("@")[0]
        values = [m[metric_type].get(key, 0) for m in all_metrics.values()]
        avg_metrics[metric_type][key] = sum(values) / len(values) if values else 0

    print(f"\n{'='*60}")
    print(f"Aggregate results for {task_name} ({len(all_metrics)} sub-tasks):")
    print(f"  Avg NDCG@10: {avg_metrics['NDCG'].get('NDCG@10', 0):.5f}")
    print(f"  Avg Recall@10: {avg_metrics['Recall'].get('Recall@10', 0):.5f}")

    return avg_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate FSQ model on CoIR benchmark")

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--output-dir", type=str, default="results/coir")
    parser.add_argument("--model-name", type=str, default="fsq")
    parser.add_argument("--encoder", type=str, default="Salesforce/codet5p-110m-embedding")
    parser.add_argument("--fsq-levels", type=int, default=256)
    parser.add_argument("--fsq-dim", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--compare-baseline", action="store_true",
                        help="Also evaluate CodeT5+ baseline")

    # Evaluation mode
    parser.add_argument("--official", action="store_true",
                        help="Use official COIR evaluation (leaderboard-compatible)")

    # Task selection - Full 10-task CoIR leaderboard
    # codetrans-dl, stackoverflow-qa, apps, codefeedback-mt, codefeedback-st,
    # codetrans-contest, synthetic-text2sql, cosqa, codesearchnet, codesearchnet-ccr
    LEADERBOARD_TASKS = [
        "codetrans-dl", "stackoverflow-qa", "apps",
        "codefeedback-mt", "codefeedback-st", "codetrans-contest",
        "synthetic-text2sql", "cosqa",
        "codesearchnet", "codesearchnet-ccr",
    ]
    parser.add_argument("--tasks", nargs="+", default=LEADERBOARD_TASKS,
                        help="Tasks to evaluate (default: full 10-task leaderboard)")

    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device} (int8 search)")

    # Prepare output directory
    output_dir = Path(args.output_dir) / args.model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load FSQ model
    print("\nLoading FSQ model...")
    fsq_model = FSQModel(
        checkpoint_path=args.checkpoint,
        model_name=args.encoder,
        fsq_levels=args.fsq_levels,
        fsq_dim=args.fsq_dim,
        device="auto",
        batch_size=args.batch_size,
    )

    # Optionally load baseline
    baseline_model = None
    if args.compare_baseline:
        print("\nLoading CodeT5+ baseline...")
        baseline_model = CodeT5PBaseline(
            model_name=args.encoder,
            device=str(device),
            batch_size=args.batch_size,
        )

    # Run evaluation
    if args.official:
        # Use official COIR evaluation (leaderboard-compatible)
        print("\n" + "=" * 60)
        print("OFFICIAL COIR EVALUATION (Leaderboard Mode)")
        print("=" * 60)

        results = run_official_coir_eval(
            fsq_model,
            task_names=args.tasks,
            output_dir=output_dir,
            batch_size=args.batch_size,
        )

        # Official COIR saves results directly to output folder
        print(f"\nResults saved to {output_dir}")

        # Also run baseline if requested
        if baseline_model:
            print("\nRunning baseline evaluation...")
            baseline_output = Path(args.output_dir) / "codet5p_baseline"
            baseline_results = run_official_coir_eval(
                baseline_model,
                task_names=args.tasks,
                output_dir=baseline_output,
                batch_size=args.batch_size,
            )
            print(f"Baseline results saved to {baseline_output}")

    else:
        # Use custom evaluation (for debugging/development)
        all_results = {"fsq": {}}
        if baseline_model:
            all_results["baseline"] = {}

        for task_name in args.tasks:
            # Evaluate FSQ
            metrics = evaluate_model(
                fsq_model, task_name, output_dir, f"FSQ ({args.model_name})"
            )
            all_results["fsq"][task_name] = metrics

            # Evaluate baseline
            if baseline_model:
                baseline_output = Path(args.output_dir) / "codet5p_baseline"
                metrics = evaluate_model(
                    baseline_model, task_name, baseline_output, "CodeT5+ Baseline"
                )
                all_results["baseline"][task_name] = metrics

        # Print summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)

        print(f"\n{'Task':<30} {'FSQ NDCG@10':>12}", end="")
        if baseline_model:
            print(f" {'Baseline':>12} {'Diff':>10}", end="")
        print()

        print("-" * 70)

        for task_name in args.tasks:
            fsq_ndcg = all_results["fsq"][task_name]["NDCG"]["NDCG@10"]
            print(f"{task_name:<30} {fsq_ndcg:>12.5f}", end="")

            if baseline_model:
                base_ndcg = all_results["baseline"][task_name]["NDCG"]["NDCG@10"]
                diff = fsq_ndcg - base_ndcg
                diff_pct = (diff / base_ndcg) * 100
                print(f" {base_ndcg:>12.5f} {diff_pct:>+9.1f}%", end="")
            print()

        # Save summary
        summary_file = output_dir / "summary.json"
        with open(summary_file, "w") as f:
            json.dump(all_results, f, indent=2)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
