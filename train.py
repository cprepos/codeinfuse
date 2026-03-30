"""
Training script for FSQ Retrieval model.

Fine-tunes CodeT5+ with FSQ head using cosine similarity preservation loss.
Uses CoIR's CodeSearchNet data for training.
"""

import os
import sys
import json
import argparse
import subprocess
import time
import signal
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# DeepSpeed import (fails later if requested but missing)

from model import CodeT5PlusFSQ, FSQLoss, load_tokenizer
from fsq import IntegerSimilarity, BitPackedStorage


def _load_codenet_lang(args):
    """Load one language from one CodeNet dataset (module-level for pickling)."""
    from datasets import load_dataset
    dataset_type, hf_path, lang_config, samples_per_lang = args
    results = []
    try:
        ds = load_dataset(hf_path, lang_config, split="train", streaming=True)
        lang_count = 0
        for row in ds:
            if lang_count >= samples_per_lang:
                break
            if row.get("status", "") != "Accepted":
                continue
            p_id = row.get("p_id", "")
            code = row.get("code", "")
            s_id = row.get("s_id", "")
            if p_id and code:
                results.append((p_id, lang_config, code, s_id))
                lang_count += 1
        return dataset_type, lang_config, lang_count, results, None
    except Exception as e:
        return dataset_type, lang_config, 0, [], str(e)


class CodeRetrievalDataset(Dataset):
    """
    Code retrieval dataset using HuggingFace datasets.

    NO CoIR TEST DATA - uses clean training data only:
    - sentence-transformers/codesearchnet (1.38M code pairs)
    - nomic-ai/cornstack-* (89M+ code pairs)
    - Optional text pairs for English understanding

    Each sample contains (query, document) pairs for contrastive learning.
    """

    # Available HuggingFace datasets for code retrieval
    # WARNING: Do NOT use codesearchnet - it overlaps with CoIR test data!
    CODE_DATASETS = {
        # Mixed 6-language bundle (6M pairs)
        "cornstack-6lang": "nthakur/cornstack-6-langs-v1-tevatron-6M",
        # Individual languages for fine-grained tuning
        "cornstack-python": "nomic-ai/cornstack-python-v1",      # 23.6M pairs
        "cornstack-java": "nomic-ai/cornstack-java-v1",          # 22.9M pairs
        "cornstack-javascript": "nomic-ai/cornstack-javascript-v1",  # ~20M pairs
        "cornstack-go": "nomic-ai/cornstack-go-v1",              # ~10M pairs
        "cornstack-php": "nomic-ai/cornstack-php-v1",            # ~15M pairs
        "cornstack-ruby": "nomic-ai/cornstack-ruby-v1",          # ~5M pairs
    }

    # Competitive programming datasets - FOR: apps, codetrans-contest tasks
    # Format: "name": ("hf_path", column_mapping, special_handler)
    ALGO_DATASETS = {
        "codecontests": ("deepmind/code_contests", {"query": "description", "doc": "solutions"}),
        "bytedance-contests": ("ByteDance-Seed/code-contests-plus", {"query": "description", "doc": "correct_submissions"}),
        "codeforces-python": ("MatrixStudio/codeforces-python-submissions", {"query": "problem-description", "doc": "code"}),
        "leetcode": ("LongQ/leetcode_python", {"query": "problem_description", "doc": "solution_code"}),
    }

    # Text-to-SQL datasets - FOR: synthetic-text2sql task
    SQL_DATASETS = {
        "gretel-sql": ("gretelai/synthetic_text_to_sql", {"query": "sql_prompt", "doc": "sql"}),
    }

    # Code-to-Code datasets - FOR: codesearchnet-ccr (Code Context Retrieval)
    # POJ-104: same label = same problem = functionally equivalent code
    CODE_CLONE_DATASETS = {
        "poj104": "google/code_x_glue_cc_clone_detection_poj104",  # 52K C++ samples
    }

    # Code Translation datasets - FOR: codetrans-contest
    # WARNING: Rosetta Code IS IN CoIR codetrans-contest (via CodeTransOcean) - DO NOT USE!
    # SAFE: IBM CodeNet (from AIZU Online Judge + AtCoder, NOT Rosetta Code)
    # Using iNeil77/CodeNet which has p_id (problem ID) for proper grouping
    CODE_TRANS_DATASETS = {
        "codenet-trans": "iNeil77/CodeNet",  # Cross-language translation pairs
        # LEAKED - DO NOT USE: "rosetta-code" (in CoIR codetrans-contest)
    }

    # Code Clone datasets - FOR: codesearchnet-ccr
    # Same-language clone pairs (same problem, different submissions)
    CODE_CLONE_CCR_DATASETS = {
        "codenet-clone": "iNeil77/CodeNet",  # Same-language clone pairs for CCR
    }

    # All languages available in iNeil77/CodeNet
    CODENET_LANGUAGES = [
        "Python", "C++", "Java", "C", "Go", "Ruby", "JavaScript", "Rust",
        "C#", "Kotlin", "Swift", "Scala", "Haskell", "PHP", "Perl",
        "TypeScript", "Lua", "Julia", "F#", "Clojure", "Erlang", "Elixir",
        "OCaml", "Lisp", "Fortran", "Pascal", "COBOL", "D", "Dart",
        "Objective-C", "Visual Basic", "Ada", "Bash", "Prolog", "Racket", "Ceylon", "Dash"
    ]

    # DL Framework translation - FOR: codetrans-dl
    # WARNING: CodeTransOcean IS IN CoIR codetrans-dl test data - DO NOT USE!
    # SAFE: Synthetic translations using Qwen2.5-Coder-32B from The Stack PyTorch code
    DL_TRANS_DATASETS = {
        # Synthetic: PyTorch -> PaddlePaddle/MXNet (generated with Qwen-32B)
        "synthetic-dl-trans": "data/dl_translations.json",  # ~5680 pairs
        # LEAKED - DO NOT USE: "codetransocean" (in CoIR codetrans-dl)
    }

    # Synthetic algorithm pairs - FOR: general algorithm understanding
    # Covers binary search, DP, linked lists, graphs, etc.
    SYNTHETIC_ALGO_DATASETS = {
        "synthetic-algo": "data/algo_pairs.json",  # ~40 pairs of key algorithms
    }

    # Instruct datasets - CRITICAL for understanding instruction-style queries
    # WARNING: magicoder/evol-instruct ARE IN CoIR codefeedback test data - DO NOT USE!
    INSTRUCT_DATASETS = {
        # SAFE - from TACO + Stack V2, no CoIR overlap
        "opencode-instruct": ("nvidia/OpenCodeInstruct", {"query": "input", "doc": "output"}),  # 5M
        # SAFE - from text-davinci-003, no CoIR overlap
        "code-alpaca": ("iamtarun/code_instructions_120k_alpaca", {"query": "instruction", "doc": "output"}),  # 120K
        # LEAKED - DO NOT USE: magicoder, evol-instruct (in CoIR codefeedback)
    }

    # Text QA datasets for English understanding (prevent forgetting)
    # Format: "name": ("hf_path", "config", column_mapping)
    TEXT_DATASETS = {
        "nq": ("sentence-transformers/natural-questions", None, {"query": "query", "doc": "answer"}),
        "gooaq": ("sentence-transformers/gooaq", None, {"query": "question", "doc": "answer"}),
        "stackexchange-so": ("flax-sentence-embeddings/stackexchange_title_body_jsonl", None, {"query": "texts[0]", "doc": "texts[1]"}),  # texts is [title, body]
    }

    # Sampling rates per dataset (1.0 = use all, 0.5 = use 50%, etc.)
    # Tune these to balance task performance across CoIR tasks
    # NOTE: codenet-trans and codenet-clone support "oversampling" >1.0 via combinatorics
    #       (more language pairs / solution combinations) - see pair generation code
    SAMPLING_RATES = {
        # Code search - base bundle at 0.4, individual langs for tuning
        # Languages below baseline get +0.01 boost
        "cornstack-6lang": 0.45,      # Boosted base (+0.05)
        "cornstack-python": 0.16,     # -1% vs baseline, boost
        "cornstack-java": 0.16,       # -1% vs baseline, boost
        "cornstack-javascript": 0.16, # -1% vs baseline, boost
        "cornstack-go": 0.16,         # -1% vs baseline, boost
        "cornstack-php": 0.16,        # -2% vs baseline, boost
        "cornstack-ruby": 0.15,       # +1% vs baseline, keep
        # Algorithms - reduce (apps +29%, codetrans-contest +17% = overfitting)
        "codecontests": 0.8,
        "bytedance-contests": 0.8,
        "leetcode": 0.8,
        "synthetic-algo": 1.0,
        # Code-to-Code - FOR: codesearchnet-ccr
        "poj104": 1.0,
        # CodeNet Translation - FOR: codetrans-contest (>1.0 = more lang pairs via combinatorics)
        "codenet-trans": 1.25,  # 25% more diverse pairs (4→5 per problem)
        # CodeNet Clones - FOR: codesearchnet-ccr (>1.0 = more solution combos via combinatorics)
        "codenet-clone": 1.25,  # 25% more diverse pairs (4→5 per problem/lang)
        # SQL
        "gretel-sql": 1.0,
        # Instruct
        "opencode-instruct": 1.0,
        "code-alpaca": 1.0,
        # Text QA
        "stackexchange-so": 1.0,
        "gooaq": 1.0,
    }

    def __init__(
        self,
        datasets: List[str] = None,
        max_samples: int = None,
        include_text: bool = False,
        local_rank: int = 0,
    ):
        from datasets import load_dataset
        import torch.distributed as dist
        from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

        self.samples = []
        self.local_rank = local_rank

        NUM_PROC = 8  # Parallel workers for dataset generation
        NUM_LOADERS = 4  # Parallel dataset loaders

        # In distributed training, rank 0 loads and broadcasts to other ranks (no disk I/O on non-main)
        is_main = local_rank == 0
        is_distributed = dist.is_initialized()

        if is_distributed and not is_main:
            # Non-main ranks: receive samples directly via broadcast (skip all loading)
            print(f"[Rank {local_rank}] Waiting for rank 0 to broadcast samples...", flush=True)
            samples_list = [None]
            dist.broadcast_object_list(samples_list, src=0)
            self.samples = samples_list[0]
            print(f"[Rank {local_rank}] Received {len(self.samples)} samples from rank 0", flush=True)
            return  # Skip all loading code

        # Default: ALL diverse datasets for full CoIR task coverage
        # WARNING: Do NOT use magicoder/evol-instruct/codetransocean/rosetta-code - they are IN CoIR test data!
        if datasets is None:
            datasets = [
                # Code search - 6-language bundle (~2.7M at 0.45 rate)
                # NOTE: Individual lang datasets removed - wrong format (query/document) & too large (10-24M each)
                "cornstack-6lang",
                # Algorithms (25K+ pairs) - FOR: apps (at 0.8 rate)
                "codecontests", "bytedance-contests",
                # LeetCode (2.5K) - NOT in CoIR (at 0.8 rate)
                "leetcode",
                # Synthetic algorithm pairs - binary search, DP, linked lists, graphs
                "synthetic-algo",
                # Code-to-Code (52K C++) - FOR: codesearchnet-ccr
                "poj104",
                # CodeNet Translation - FOR: codetrans-contest
                "codenet-trans",
                # CodeNet Clones - FOR: codesearchnet-ccr
                "codenet-clone",
                # SQL (100K pairs) - FOR: synthetic-text2sql
                "gretel-sql",
                # Instruct (5M+120K) - FOR: codefeedback-mt/st (SAFE sources only!)
                "opencode-instruct", "code-alpaca",
                # Text QA - FOR: stackoverflow-qa + English understanding
                "stackexchange-so", "gooaq",
            ]

        # Helper to apply sampling rate
        import random
        def apply_sampling_rate(ds, ds_name, ds_obj):
            """Subsample dataset based on SAMPLING_RATES config."""
            rate = self.SAMPLING_RATES.get(ds_name, 1.0)
            if rate >= 1.0:
                return ds
            target_size = int(len(ds) * rate)
            if target_size < len(ds):
                indices = random.sample(range(len(ds)), target_size)
                ds = ds.select(sorted(indices))
                print(f"  Sampled {target_size}/{len(ds_obj)} ({rate:.0%}) for {ds_name}", flush=True)
            return ds

        def should_sample(ds_name):
            """Returns True if this sample should be included based on sampling rate."""
            rate = self.SAMPLING_RATES.get(ds_name, 1.0)
            return rate >= 1.0 or random.random() < rate

        for ds_name in datasets:
            try:
                # === CODE SEARCH DATASETS ===
                if ds_name in self.CODE_DATASETS:
                    hf_name = self.CODE_DATASETS[ds_name]
                    print(f"Loading code dataset: {hf_name}...", flush=True)
                    ds = load_dataset(hf_name, split="train", num_proc=NUM_PROC)
                    ds_full = ds  # Keep reference for logging
                    ds = apply_sampling_rate(ds, ds_name, ds_full)

                    # Handle different column names
                    if "query" in ds.column_names and "positive_passages" in ds.column_names:
                        # CoRNStack tevatron format
                        query_col, doc_col = "query", "positive_passages"
                    else:
                        print(f"  Unknown format: {ds.column_names}", flush=True)
                        continue

                    # Limit dataset size first if needed
                    if max_samples and len(ds) > max_samples:
                        ds = ds.select(range(max_samples))

                    # Parallel processing with Dataset.map()
                    def process_cornstack(batch):
                        queries = []
                        codes = []
                        for query, passages in zip(batch[query_col], batch[doc_col]):
                            if passages and len(passages) > 0:
                                doc = passages[0].get("text", "") if isinstance(passages[0], dict) else str(passages[0])
                                if query and doc:
                                    queries.append(str(query)[:2000])
                                    codes.append(str(doc)[:4000])
                        return {"query": queries, "code": codes}

                    print(f"  Processing {len(ds)} rows in parallel...", flush=True)
                    processed = ds.map(
                        process_cornstack,
                        batched=True,
                        batch_size=10000,
                        num_proc=NUM_PROC,
                        remove_columns=ds.column_names,
                        desc=f"  {ds_name}",
                    )

                    # Add to samples - iterate directly (Arrow is efficient)
                    print(f"  Converting {len(processed)} rows to samples...", flush=True)
                    for i, row in enumerate(tqdm(processed, desc=f"  {ds_name} convert", disable=(local_rank != 0))):
                        self.samples.append({
                            "query": row["query"],
                            "code": row["code"],
                            "source": ds_name,
                        })

                    print(f"  Loaded {len(processed)} pairs from {ds_name}", flush=True)

                # === COMPETITIVE PROGRAMMING DATASETS ===
                elif ds_name in self.ALGO_DATASETS:
                    hf_path, col_map = self.ALGO_DATASETS[ds_name]
                    print(f"Loading algo dataset: {hf_path}...")

                    # codeforces-python is huge, use streaming
                    if ds_name == "codeforces-python":
                        ds = load_dataset(hf_path, split="train", streaming=True)
                    else:
                        ds = load_dataset(hf_path, split="train", num_proc=NUM_PROC)

                    count = 0
                    total = len(ds) if hasattr(ds, '__len__') else None
                    for row in tqdm(ds, total=total, desc=f"  {ds_name}", disable=(local_rank != 0)):
                        if max_samples and count >= max_samples:
                            break

                        query = row.get(col_map["query"], "")
                        solutions = row.get(col_map["doc"], {})

                        # Handle different solution formats
                        doc = None
                        if isinstance(solutions, dict) and "solution" in solutions:
                            # deepmind/code_contests format: dict with 'solution' list
                            sol_list = solutions["solution"]
                            if sol_list and len(sol_list) > 0:
                                doc = sol_list[0]
                        elif isinstance(solutions, list) and len(solutions) > 0:
                            # ByteDance format: list of dicts with 'code' key
                            if isinstance(solutions[0], dict) and "code" in solutions[0]:
                                doc = solutions[0]["code"]
                            else:
                                doc = str(solutions[0])
                        elif isinstance(solutions, str):
                            # Direct string (codeforces-python, leetcode)
                            doc = solutions

                        if not doc:
                            continue

                        if query and doc:
                            repeat_count = should_sample(ds_name)
                            for _ in range(repeat_count):
                                self.samples.append({
                                    "query": str(query)[:2000],
                                    "code": str(doc)[:4000],
                                    "source": ds_name,
                                })
                                count += 1

                    rate = self.SAMPLING_RATES.get(ds_name, 1.0)
                    print(f"  Loaded {count} pairs from {ds_name} (rate={rate:.0%})")

                # === SQL DATASETS ===
                elif ds_name in self.SQL_DATASETS:
                    hf_path, col_map = self.SQL_DATASETS[ds_name]
                    print(f"Loading SQL dataset: {hf_path}...")
                    ds = load_dataset(hf_path, split="train", num_proc=NUM_PROC)

                    count = 0
                    total = len(ds) if hasattr(ds, '__len__') else None
                    for row in tqdm(ds, total=total, desc=f"  {ds_name}", disable=(local_rank != 0)):
                        if max_samples and count >= max_samples:
                            break

                        query = row.get(col_map["query"], "")
                        doc = row.get(col_map["doc"], "")

                        if query and doc:
                            self.samples.append({
                                "query": str(query)[:2000],
                                "code": str(doc)[:4000],
                                "source": ds_name,
                            })
                            count += 1

                    print(f"  Loaded {count} pairs from {ds_name}")

                # === CODE-TO-CODE DATASETS (for codesearchnet-ccr) ===
                elif ds_name in self.CODE_CLONE_DATASETS:
                    hf_path = self.CODE_CLONE_DATASETS[ds_name]
                    print(f"Loading code-to-code dataset: {hf_path}...")
                    ds = load_dataset(hf_path, split="train", num_proc=NUM_PROC)

                    # Group codes by label (problem ID) - same label = same functionality
                    from collections import defaultdict
                    codes_by_label = defaultdict(list)
                    total = len(ds) if hasattr(ds, '__len__') else None
                    for row in tqdm(ds, total=total, desc=f"  {ds_name}", disable=(local_rank != 0)):
                        label = row.get("label")
                        code = row.get("code", "")
                        if label is not None and code:
                            codes_by_label[label].append(code)

                    # Create pairs: code1 -> code2 (same problem, different solution)
                    count = 0
                    for label, codes in codes_by_label.items():
                        if len(codes) < 2:
                            continue
                        for i in range(min(len(codes) - 1, 10)):  # Max 10 pairs per problem
                            if max_samples and count >= max_samples:
                                break
                            self.samples.append({
                                "query": str(codes[i])[:2000],
                                "code": str(codes[i + 1])[:4000],
                                "source": ds_name,
                            })
                            count += 1
                        if max_samples and count >= max_samples:
                            break

                    print(f"  Loaded {count} code-to-code pairs from {ds_name}")

                # === CODENET (BOTH TRANSLATION AND CLONES - LOADED SIMULTANEOUSLY) ===
                elif ds_name in ("codenet-trans", "codenet-clone"):
                    # Skip if we already loaded both (they're loaded together)
                    if hasattr(self, '_codenet_loaded') and self._codenet_loaded:
                        continue
                    self._codenet_loaded = True

                    from collections import defaultdict
                    from concurrent.futures import ProcessPoolExecutor, as_completed
                    import random as rng

                    trans_path = self.CODE_TRANS_DATASETS.get("codenet-trans", "iNeil77/CodeNet")
                    clone_path = self.CODE_CLONE_CCR_DATASETS.get("codenet-clone", "iNeil77/CodeNet")
                    samples_per_lang = 100000

                    print(f"Loading BOTH CodeNet datasets simultaneously...")
                    print(f"  Translation: {trans_path}")
                    print(f"  Clone: {clone_path}")

                    # Build task list: all languages × both datasets = 74 tasks
                    tasks = []
                    for lang in self.CODENET_LANGUAGES:
                        tasks.append(("trans", trans_path, lang, samples_per_lang))
                        tasks.append(("clone", clone_path, lang, samples_per_lang))

                    # Results storage
                    trans_by_pid = defaultdict(lambda: defaultdict(list))
                    clone_by_pid = defaultdict(lambda: defaultdict(list))

                    # Load ALL languages from BOTH datasets in parallel (20 processes)
                    # Uses module-level _load_codenet_lang for pickling
                    with ProcessPoolExecutor(max_workers=20) as executor:
                        futures = {executor.submit(_load_codenet_lang, task): task for task in tasks}
                        for future in as_completed(futures):
                            dataset_type, lang_config, lang_count, results, error = future.result()
                            prefix = "T" if dataset_type == "trans" else "C"
                            if error:
                                print(f"    [{prefix}] {lang_config}: skipped ({error})", flush=True)
                            elif lang_count > 0:
                                target = trans_by_pid if dataset_type == "trans" else clone_by_pid
                                for p_id, lang, code, s_id in results:
                                    target[p_id][lang].append((code, s_id))
                                print(f"    [{prefix}] {lang_config}: {lang_count} accepted", flush=True)

                    # === Process TRANSLATION pairs ===
                    multi_lang = {p: d for p, d in trans_by_pid.items() if len(d) >= 2}
                    print(f"  Found {len(multi_lang)} problems with 2+ languages (translation)")

                    trans_count = 0
                    trans_rate = self.SAMPLING_RATES.get("codenet-trans", 1.0)
                    # Rate controls max pairs per problem: 1.0=4, 1.2=5 (25% more), 1.5=6
                    max_pairs_per_problem = round(4 * trans_rate)

                    for p_id, langs_dict in multi_lang.items():
                        lang_list = list(langs_dict.keys())
                        rng.shuffle(lang_list)  # Randomize which language pairs we pick

                        # Build all possible language pairs, then sample diverse ones
                        all_lang_pairs = [(l1, l2) for i, l1 in enumerate(lang_list)
                                          for l2 in lang_list[i+1:]]
                        rng.shuffle(all_lang_pairs)

                        problem_count = 0
                        for lang1, lang2 in all_lang_pairs:
                            if problem_count >= max_pairs_per_problem:
                                break
                            # Pick DIFFERENT solutions each time for diversity
                            code1, _ = rng.choice(langs_dict[lang1])
                            code2, _ = rng.choice(langs_dict[lang2])
                            self.samples.append({
                                "query": str(code1)[:2000],
                                "code": str(code2)[:4000],
                                "source": f"codenet-trans-{lang1}-{lang2}",
                            })
                            trans_count += 1
                            problem_count += 1

                    print(f"  Loaded {trans_count} translation pairs (rate={trans_rate}, max_pairs={max_pairs_per_problem})")

                    # === Process CLONE pairs ===
                    print(f"  Found {len(clone_by_pid)} unique problems (clone)")

                    clone_count = 0
                    clone_rate = self.SAMPLING_RATES.get("codenet-clone", 1.0)
                    # Rate controls max pairs per problem/lang: 1.0=4, 1.2=5 (25% more), 1.5=6
                    max_pairs_per_lang = round(4 * clone_rate)
                    all_problems = list(clone_by_pid.keys())
                    rng.shuffle(all_problems)

                    for p_id in all_problems:
                        for lang, solutions in clone_by_pid[p_id].items():
                            n = len(solutions)
                            if n >= 2:
                                # Sample random pairs directly (fast)
                                for _ in range(max_pairs_per_lang):
                                    i, j = rng.sample(range(n), 2)
                                    self.samples.append({
                                        "query": str(solutions[i][0])[:2000],
                                        "code": str(solutions[j][0])[:4000],
                                        "source": f"codenet-clone-{lang}",
                                    })
                                    clone_count += 1
                        if clone_count >= 300000:
                            break

                    print(f"  Loaded {clone_count} clone pairs (rate={clone_rate}, max_per_lang={max_pairs_per_lang})")

                # === DL FRAMEWORK TRANSLATION (Synthetic) ===
                elif ds_name in self.DL_TRANS_DATASETS:
                    file_path = self.DL_TRANS_DATASETS[ds_name]
                    print(f"Loading synthetic DL translations: {file_path}...")

                    if os.path.exists(file_path):
                        with open(file_path, 'r') as f:
                            translations = json.load(f)

                        count = 0
                        for item in translations:
                            if max_samples and count >= max_samples:
                                break

                            # Synthetic format: {"query": pytorch_code, "code": translated_code, "source_framework": "pytorch", "target_framework": "paddle/mxnet"}
                            query = item.get("query", "")
                            doc = item.get("code", "")
                            target = item.get("target_framework", "unknown")

                            if query and doc:
                                self.samples.append({
                                    "query": str(query)[:2000],
                                    "code": str(doc)[:4000],
                                    "source": f"{ds_name}-pytorch-{target}",
                                })
                                count += 1

                        print(f"  Loaded {count} synthetic DL translation pairs")
                    else:
                        print(f"  WARNING: {file_path} not found - run generate_dl_translations.py first")

                # === SYNTHETIC ALGORITHM PAIRS ===
                elif ds_name in self.SYNTHETIC_ALGO_DATASETS:
                    file_path = self.SYNTHETIC_ALGO_DATASETS[ds_name]
                    print(f"Loading synthetic algorithm pairs: {file_path}...")

                    if os.path.exists(file_path):
                        with open(file_path, 'r') as f:
                            algo_pairs = json.load(f)

                        count = 0
                        for item in algo_pairs:
                            if max_samples and count >= max_samples:
                                break

                            query = item.get("query", "")
                            doc = item.get("code", "")

                            if query and doc:
                                self.samples.append({
                                    "query": str(query)[:2000],
                                    "code": str(doc)[:4000],
                                    "source": ds_name,
                                })
                                count += 1

                        print(f"  Loaded {count} synthetic algorithm pairs")
                    else:
                        print(f"  WARNING: {file_path} not found")

                # === INSTRUCT DATASETS ===
                elif ds_name in self.INSTRUCT_DATASETS:
                    hf_path, col_map = self.INSTRUCT_DATASETS[ds_name]
                    print(f"Loading instruct dataset: {hf_path}...", flush=True)

                    # OpenCodeInstruct is huge - load subset directly
                    if ds_name == "opencode-instruct":
                        # Limit to 500K samples for efficiency
                        limit = min(max_samples, 500000) if max_samples else 500000
                        ds = load_dataset(hf_path, split=f"train[:{limit}]", num_proc=NUM_PROC)
                    else:
                        ds = load_dataset(hf_path, split="train", num_proc=NUM_PROC)
                        if max_samples and len(ds) > max_samples:
                            ds = ds.select(range(max_samples))

                    query_col, doc_col = col_map["query"], col_map["doc"]

                    def process_instruct(batch):
                        queries = []
                        codes = []
                        for q, d in zip(batch[query_col], batch[doc_col]):
                            if q and d:
                                queries.append(str(q)[:2000])
                                codes.append(str(d)[:4000])
                        return {"query": queries, "code": codes}

                    print(f"  Processing {len(ds)} rows in parallel...", flush=True)
                    processed = ds.map(
                        process_instruct,
                        batched=True,
                        batch_size=10000,
                        num_proc=NUM_PROC,
                        remove_columns=ds.column_names,
                        desc=f"  {ds_name}",
                    )

                    print(f"  Converting {len(processed)} rows...", flush=True)
                    for row in tqdm(processed, desc=f"  {ds_name} convert", disable=(local_rank != 0)):
                        self.samples.append({
                            "query": row["query"],
                            "code": row["code"],
                            "source": ds_name,
                        })

                    print(f"  Loaded {len(processed)} pairs from {ds_name}", flush=True)

                # === TEXT QA DATASETS ===
                elif ds_name in self.TEXT_DATASETS:
                    hf_path, config, col_map = self.TEXT_DATASETS[ds_name]
                    print(f"Loading text dataset: {hf_path} (config={config})...", flush=True)

                    # Limit large datasets
                    if ds_name == "gooaq":
                        limit = min(max_samples, 500000) if max_samples else 500000
                        ds = load_dataset(hf_path, split=f"train[:{limit}]", num_proc=NUM_PROC)
                    elif ds_name == "stackexchange-so":
                        # stackexchange is 25M, limit to 500K
                        limit = min(max_samples, 500000) if max_samples else 500000
                        ds = load_dataset(hf_path, split=f"train[:{limit}]", num_proc=NUM_PROC)
                    elif config:
                        ds = load_dataset(hf_path, config, split="train", num_proc=NUM_PROC)
                    else:
                        ds = load_dataset(hf_path, split="train", num_proc=NUM_PROC)

                    if max_samples and len(ds) > max_samples:
                        ds = ds.select(range(max_samples))

                    query_col, doc_col = col_map["query"], col_map["doc"]

                    # Special handling for stackexchange (texts is [title, body])
                    if ds_name == "stackexchange-so":
                        def process_text(batch):
                            queries = []
                            codes = []
                            for texts in batch["texts"]:
                                if texts and len(texts) >= 2:
                                    q, d = texts[0], texts[1]
                                    if q and d:
                                        queries.append(str(q)[:2000])
                                        codes.append(str(d)[:4000])
                            return {"query": queries, "code": codes}
                    else:
                        def process_text(batch):
                            queries = []
                            codes = []
                            for q, d in zip(batch[query_col], batch[doc_col]):
                                if q and d:
                                    queries.append(str(q)[:2000])
                                    codes.append(str(d)[:4000])
                            return {"query": queries, "code": codes}

                    print(f"  Processing {len(ds)} rows in parallel...", flush=True)
                    processed = ds.map(
                        process_text,
                        batched=True,
                        batch_size=10000,
                        num_proc=NUM_PROC,
                        remove_columns=ds.column_names,
                        desc=f"  {ds_name}",
                    )

                    print(f"  Converting {len(processed)} rows...", flush=True)
                    for row in tqdm(processed, desc=f"  {ds_name} convert", disable=(local_rank != 0)):
                        self.samples.append({
                            "query": row["query"],
                            "code": row["code"],
                            "source": ds_name,
                        })

                    print(f"  Loaded {len(processed)} pairs from {ds_name}", flush=True)

                else:
                    print(f"  Unknown dataset: {ds_name}")

            except Exception as e:
                import traceback
                print(f"Warning: Could not load {ds_name}: {e}")
                traceback.print_exc()

        print(f"Total: {len(self.samples)} training pairs", flush=True)

        # Broadcast samples to other ranks (they're waiting)
        if is_distributed and is_main:
            print(f"[Rank 0] Broadcasting {len(self.samples)} samples to other ranks...", flush=True)
            samples_list = [self.samples]
            dist.broadcast_object_list(samples_list, src=0)
            print(f"[Rank 0] Broadcast complete", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return sample["query"], sample["code"], sample.get("source", "unknown")


def collate_fn(batch, tokenizer, max_length=512):
    """Collate function for DataLoader."""
    queries, codes, tasks = zip(*batch)

    # Tokenize queries
    query_inputs = tokenizer(
        list(queries),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    # Tokenize codes
    code_inputs = tokenizer(
        list(codes),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    return {
        "query_input_ids": query_inputs["input_ids"],
        "query_attention_mask": query_inputs["attention_mask"],
        "code_input_ids": code_inputs["input_ids"],
        "code_attention_mask": code_inputs["attention_mask"],
        "tasks": tasks,
    }


def train_epoch(
    model: CodeT5PlusFSQ,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: FSQLoss,
    device: torch.device,
    epoch: int,
    gradient_accumulation_steps: int = 1,
    scaler: GradScaler = None,
    start_step: int = 0,
    save_callback=None,
    save_interval_steps: int = 500,
    mini_coir_state: dict = None,
    check_results_callback=None,
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_contrastive = 0
    total_similarity = 0
    num_batches = 0
    use_fp16 = scaler is not None

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    optimizer.zero_grad()

    for step, batch in enumerate(pbar):
        # Skip steps if resuming mid-epoch
        if step < start_step:
            if step % 100 == 0:
                pbar.set_description(f"Epoch {epoch} (skipping to step {start_step})")
            continue
        # Move to device
        query_ids = batch["query_input_ids"].to(device)
        query_mask = batch["query_attention_mask"].to(device)
        code_ids = batch["code_input_ids"].to(device)
        code_mask = batch["code_attention_mask"].to(device)

        # Forward pass with optional autocast for fp16
        with autocast(enabled=use_fp16):
            # Forward pass for queries
            query_outputs = model(
                query_ids, query_mask,
                return_encoder_emb=True,
            )

            # Forward pass for codes
            code_outputs = model(
                code_ids, code_mask,
                return_encoder_emb=True,
            )

            # Contrastive loss: FSQ query embeddings should match FSQ code embeddings
            losses = loss_fn(
                query_outputs["fsq_emb"],
                code_outputs["fsq_emb"],
            )

            # Also preserve similarity to encoder embeddings (only if same dimension)
            fsq_dim = query_outputs["fsq_emb"].shape[-1]
            enc_dim = query_outputs["encoder_emb"].shape[-1]

            if fsq_dim == enc_dim:
                encoder_loss_q = loss_fn(
                    query_outputs["fsq_emb"],
                    query_outputs["encoder_emb"],
                )
                encoder_loss_c = loss_fn(
                    code_outputs["fsq_emb"],
                    code_outputs["encoder_emb"],
                )
                loss = losses["total"] + 0.5 * (encoder_loss_q["total"] + encoder_loss_c["total"])
            else:
                # Skip encoder loss when FSQ dim != encoder dim
                loss = losses["total"]
            loss = loss / gradient_accumulation_steps

        # Backward with scaler for fp16
        if use_fp16:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % gradient_accumulation_steps == 0:
            if use_fp16:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()

        # Logging
        total_loss += loss.item() * gradient_accumulation_steps
        total_contrastive += losses.get("contrastive", torch.tensor(0)).item()
        total_similarity += losses.get("similarity", torch.tensor(0)).item()
        num_batches += 1

        # Check for mini_coir results periodically
        if check_results_callback and step % 10 == 0:
            check_results_callback()

        # Build progress bar postfix with mini_coir status
        current_lr = optimizer.param_groups[0]['lr']
        postfix = {
            "loss": f"{total_loss / num_batches:.4f}",
            "contr": f"{total_contrastive / num_batches:.4f}",
            "lr": f"{current_lr:.2e}",
        }
        if mini_coir_state:
            postfix["val"] = mini_coir_state.get("status", "waiting")
        pbar.set_postfix(postfix)

        # Periodic mid-epoch save
        if save_callback and step > 0 and step % save_interval_steps == 0:
            save_callback(epoch, step)

    return {
        "loss": total_loss / num_batches,
        "contrastive": total_contrastive / num_batches,
        "similarity": total_similarity / num_batches,
    }


def train_epoch_deepspeed(
    model_engine,  # DeepSpeed model engine
    dataloader: DataLoader,
    loss_fn: FSQLoss,
    epoch: int,
    local_rank: int = 0,
    start_step: int = 0,
    save_callback=None,  # callback(epoch, step) for periodic saves
    save_interval_steps: int = 500,  # Save every N steps
    mini_coir_state: dict = None,
    check_results_callback=None,
) -> dict:
    """Train for one epoch with DeepSpeed."""
    model_engine.train()
    total_loss = 0
    total_contrastive = 0
    total_similarity = 0
    num_batches = 0

    # Only show progress on rank 0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", disable=(local_rank != 0))

    for step, batch in enumerate(pbar):
        # Skip steps if resuming mid-epoch
        if step < start_step:
            if local_rank == 0 and step % 100 == 0:
                pbar.set_description(f"Epoch {epoch} (skipping to step {start_step})")
            continue
        # Move to device (DeepSpeed handles this)
        device = model_engine.local_rank
        query_ids = batch["query_input_ids"].to(device)
        query_mask = batch["query_attention_mask"].to(device)
        code_ids = batch["code_input_ids"].to(device)
        code_mask = batch["code_attention_mask"].to(device)

        # Forward pass for queries
        query_outputs = model_engine(
            query_ids, query_mask,
            return_encoder_emb=True,
        )

        # Forward pass for codes
        code_outputs = model_engine(
            code_ids, code_mask,
            return_encoder_emb=True,
        )

        # Contrastive loss: FSQ query embeddings should match FSQ code embeddings
        losses = loss_fn(
            query_outputs["fsq_emb"],
            code_outputs["fsq_emb"],
        )

        # Also preserve similarity to encoder embeddings (only if same dimension)
        fsq_dim = query_outputs["fsq_emb"].shape[-1]
        enc_dim = query_outputs["encoder_emb"].shape[-1]

        if fsq_dim == enc_dim:
            encoder_loss_q = loss_fn(
                query_outputs["fsq_emb"],
                query_outputs["encoder_emb"],
            )
            encoder_loss_c = loss_fn(
                code_outputs["fsq_emb"],
                code_outputs["encoder_emb"],
            )
            loss = losses["total"] + 0.5 * (encoder_loss_q["total"] + encoder_loss_c["total"])
        else:
            loss = losses["total"]

        # DeepSpeed backward + step (handles gradient accumulation)
        model_engine.backward(loss)
        model_engine.step()

        # Logging
        total_loss += loss.item()
        total_contrastive += losses.get("contrastive", torch.tensor(0)).item()
        total_similarity += losses.get("similarity", torch.tensor(0)).item()
        num_batches += 1

        # Check for mini_coir results periodically (only rank 0)
        if local_rank == 0 and check_results_callback and step % 10 == 0:
            check_results_callback()

        if local_rank == 0:
            # Get current learning rate from DeepSpeed optimizer
            current_lr = model_engine.optimizer.param_groups[0]['lr']
            postfix = {
                "loss": f"{total_loss / num_batches:.4f}",
                "contr": f"{total_contrastive / num_batches:.4f}",
                "lr": f"{current_lr:.2e}",
            }
            if mini_coir_state:
                postfix["val"] = mini_coir_state.get("status", "waiting")
            pbar.set_postfix(postfix)

        # Periodic mid-epoch save (all ranks must participate for DeepSpeed)
        if save_callback and step > 0 and step % save_interval_steps == 0:
            save_callback(epoch, step)

    return {
        "loss": total_loss / num_batches,
        "contrastive": total_contrastive / num_batches,
        "similarity": total_similarity / num_batches,
    }


@torch.no_grad()
def validate(
    model: CodeT5PlusFSQ,
    dataloader: DataLoader,
    device: torch.device,
    levels: int = 8,
) -> dict:
    """Validation pass with retrieval metrics."""
    import time
    import math

    model.eval()

    all_query_fsq = []
    all_code_fsq = []
    all_query_enc = []
    all_code_enc = []
    all_query_codes = []
    all_code_codes = []

    for batch in tqdm(dataloader, desc="Validating"):
        query_ids = batch["query_input_ids"].to(device)
        query_mask = batch["query_attention_mask"].to(device)
        code_ids = batch["code_input_ids"].to(device)
        code_mask = batch["code_attention_mask"].to(device)

        query_outputs = model(query_ids, query_mask, return_encoder_emb=True, return_codes=True)
        code_outputs = model(code_ids, code_mask, return_encoder_emb=True, return_codes=True)

        all_query_fsq.append(query_outputs["fsq_emb"].cpu())
        all_code_fsq.append(code_outputs["fsq_emb"].cpu())
        all_query_enc.append(query_outputs["encoder_emb"].cpu())
        all_code_enc.append(code_outputs["encoder_emb"].cpu())
        all_query_codes.append(query_outputs["codes"].cpu())
        all_code_codes.append(code_outputs["codes"].cpu())

    # Concatenate
    query_fsq = torch.cat(all_query_fsq, dim=0)
    code_fsq = torch.cat(all_code_fsq, dim=0)
    query_enc = torch.cat(all_query_enc, dim=0)
    code_enc = torch.cat(all_code_enc, dim=0)
    query_codes = torch.cat(all_query_codes, dim=0)
    code_codes = torch.cat(all_code_codes, dim=0)

    # Compute retrieval metrics (each query[i] should match code[i])
    n_samples = min(query_fsq.size(0), 1000)
    diagonal = torch.arange(n_samples)

    # === Speed benchmarking ===
    n_speed_trials = 100

    # Sample codes for benchmarking
    q_codes = query_codes[:n_samples]
    c_codes = code_codes[:n_samples]

    # FSQ integer similarity
    if levels == 256:
        # Native int8 dot product using cuBLAS/BLAS via torch._int_mm
        bit_storage = None
        q_int8 = q_codes.to(torch.int8).contiguous()
        c_int8 = c_codes.to(torch.int8).T.contiguous()

        # Warmup
        _ = torch._int_mm(q_int8, c_int8)
        if q_int8.is_cuda:
            torch.cuda.synchronize()

        int_start = time.perf_counter()
        for _ in range(n_speed_trials):
            int_sim_matrix = torch._int_mm(q_int8, c_int8)  # Returns int32
        if q_int8.is_cuda:
            torch.cuda.synchronize()
        fsq_int_time = (time.perf_counter() - int_start) / n_speed_trials
    else:
        # LUT-based similarity for 8/16 levels
        int_sim = IntegerSimilarity(levels=levels)
        bit_storage = BitPackedStorage(levels=levels, dim=query_codes.shape[1])
        int_start = time.perf_counter()
        for _ in range(n_speed_trials):
            int_sim_matrix = int_sim.cosine_similarity_int_torch(q_codes, c_codes)
        fsq_int_time = (time.perf_counter() - int_start) / n_speed_trials

    # FSQ float similarity (current wasteful approach)
    is_cuda = query_fsq.is_cuda
    if is_cuda:
        torch.cuda.synchronize()
    fsq_start = time.perf_counter()
    for _ in range(n_speed_trials):
        fsq_sim = torch.mm(query_fsq[:n_samples], code_fsq[:n_samples].t())
    if is_cuda:
        torch.cuda.synchronize()
    fsq_float_time = (time.perf_counter() - fsq_start) / n_speed_trials

    # Encoder float32 similarity (baseline)
    if is_cuda:
        torch.cuda.synchronize()
    enc_start = time.perf_counter()
    for _ in range(n_speed_trials):
        enc_sim = torch.mm(query_enc[:n_samples], code_enc[:n_samples].t())
    if is_cuda:
        torch.cuda.synchronize()
    enc_time = (time.perf_counter() - enc_start) / n_speed_trials

    # Bit-packing benchmark (skip for 256 levels - no packing needed)
    if bit_storage is not None:
        pack_start = time.perf_counter()
        for _ in range(n_speed_trials):
            packed = bit_storage.pack(q_codes.cpu().numpy())
            unpacked = bit_storage.unpack(packed)
        pack_time = (time.perf_counter() - pack_start) / n_speed_trials
    else:
        pack_time = 0.0

    # Compute ranks for retrieval metrics
    fsq_sim = torch.mm(query_fsq[:n_samples], code_fsq[:n_samples].t())
    fsq_ranks = (fsq_sim.argsort(dim=1, descending=True) == diagonal.unsqueeze(1)).float().argmax(dim=1)

    enc_sim = torch.mm(query_enc[:n_samples], code_enc[:n_samples].t())
    enc_ranks = (enc_sim.argsort(dim=1, descending=True) == diagonal.unsqueeze(1)).float().argmax(dim=1)

    # === Storage calculations ===
    fsq_dim = query_codes.shape[1]
    enc_dim = query_enc.shape[1]

    # Three storage modes:
    # 1. Encoder float32: 4 bytes per dim
    enc_bytes = enc_dim * 4

    # 2. FSQ Performance mode: int8, 1 byte per dim (faster similarity)
    fsq_perf_bytes = fsq_dim * 1

    # 3. FSQ Compressed mode: bit-packed
    bits_per_dim = math.ceil(math.log2(levels)) if levels > 1 else 1
    fsq_comp_bytes = (bits_per_dim * fsq_dim + 7) // 8
    # For 256 levels: bits_per_dim=8, so comp_bytes = perf_bytes (no compression benefit)

    # Compression ratios
    perf_compression = enc_bytes / fsq_perf_bytes  # 4x
    comp_compression = enc_bytes / fsq_comp_bytes  # 10.67x

    metrics = {
        # Retrieval quality
        "fsq_mrr": (1.0 / (fsq_ranks.float() + 1)).mean().item(),
        "fsq_r@1": (fsq_ranks == 0).float().mean().item(),
        "fsq_r@10": (fsq_ranks < 10).float().mean().item(),
        "enc_mrr": (1.0 / (enc_ranks.float() + 1)).mean().item(),
        "enc_r@1": (enc_ranks == 0).float().mean().item(),
        "enc_r@10": (enc_ranks < 10).float().mean().item(),
        # Storage: bytes per vector
        "enc_bytes": enc_bytes,
        "fsq_perf_bytes": fsq_perf_bytes,
        "fsq_comp_bytes": fsq_comp_bytes,
        "perf_compression": perf_compression,
        "comp_compression": comp_compression,
        # Speed: similarity computation (ms)
        "enc_sim_ms": enc_time * 1000,
        "fsq_float_sim_ms": fsq_float_time * 1000,
        "fsq_int_sim_ms": fsq_int_time * 1000,
        "pack_unpack_ms": pack_time * 1000,
        # Speed ratios
        "int_vs_enc_speedup": enc_time / fsq_int_time if fsq_int_time > 0 else 1.0,
        "float_vs_enc_speedup": enc_time / fsq_float_time if fsq_float_time > 0 else 1.0,
    }

    return metrics


def save_checkpoint(
    model: CodeT5PlusFSQ,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    path: Path,
):
    """Save training checkpoint."""
    path.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }

    torch.save(checkpoint, path / f"checkpoint_epoch_{epoch}.pt")

    with open(path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


def run_validation_only(args):
    """
    Run validation in CPU-only mode (spawned as subprocess by training process).
    This allows async validation while training continues on GPU.
    """
    print(f"=== VALIDATION-ONLY MODE ===")
    print(f"Checkpoint: {args.validate_only}")
    print(f"Output: {args.val_output}")
    print(f"Epoch: {args.val_epoch}")

    device = torch.device(args.validate_device)
    print(f"Device: {device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')})")

    # Load tokenizer
    tokenizer = load_tokenizer(args.encoder)

    # Create validation dataset (small subset for quick validation)
    print(f"Loading validation dataset ({args.val_samples} samples)...")
    dataset = CodeRetrievalDataset(
        datasets=["cornstack-6lang"],  # Use main dataset for validation
        max_samples=args.val_samples * 2,  # Load 2x for split
        local_rank=0,
    )

    # Use last 50% as validation
    n_val = min(len(dataset) // 2, args.val_samples)
    val_indices = list(range(len(dataset) - n_val, len(dataset)))
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    print(f"Validation samples: {len(val_dataset)}")

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,  # Small batch for CPU
        shuffle=False,
        num_workers=2,
        collate_fn=lambda b: collate_fn(b, tokenizer),
        pin_memory=False,
    )

    # Create model and load checkpoint
    print("Loading model...")
    model = CodeT5PlusFSQ(
        model_name=args.encoder,
        fsq_levels=args.fsq_levels,
        fsq_dim=args.fsq_dim,
        freeze_encoder=True,
        pooling=args.pooling,
    )
    print(f"Encoder: {args.encoder}, Pooling: {model.pooling}")

    checkpoint_path = Path(args.validate_only)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Handle both full checkpoint format and raw state dict
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    # Check if this is an old checkpoint without learnable scale params
    has_scale_params = any("dim_scale" in k or "level_scale" in k for k in state_dict.keys())
    if not has_scale_params:
        print("  Note: Old checkpoint format - using strict=False for scale params")
    model.load_state_dict(state_dict, strict=has_scale_params)
    model.to(device)
    print(f"Model loaded from {checkpoint_path}")

    # Run validation
    print("Running validation...")
    with torch.no_grad():
        val_metrics = validate(model, val_loader, device, levels=args.fsq_levels)

    val_metrics["epoch"] = args.val_epoch
    val_metrics["checkpoint"] = str(checkpoint_path)

    # Save results
    output_path = Path(args.val_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(val_metrics, f, indent=2)

    print(f"\n=== VALIDATION COMPLETE ===")
    print(f"MRR: {val_metrics.get('mrr', 0):.4f}")
    print(f"Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train FSQ Retrieval model")

    # Model arguments
    parser.add_argument("--encoder", type=str, default="Salesforce/codet5p-110m-embedding")
    parser.add_argument("--fsq-levels", type=int, default=8)
    parser.add_argument("--fsq-dim", type=int, default=256)
    parser.add_argument("--dim-scale", type=float, default=1.0,
                        help="Initial dim_scale (default: 1.0)")
    parser.add_argument("--level-scale", type=float, default=None,
                        help="Initial level_scale (default: auto based on levels)")
    parser.add_argument("--use-layernorm", action="store_true",
                        help="Apply LayerNorm before FSQ quantization")
    parser.add_argument("--pooling", type=str, default="auto",
                        choices=["cls", "mean", "auto"],
                        help="Pooling strategy: cls (CLS token), mean (mean pooling), auto (detect from model)")
    parser.add_argument("--freeze-encoder", action="store_true")

    # Dataset arguments (HuggingFace - NO CoIR test data!)
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="HF datasets (default: ALL diverse). Options: cornstack-6lang, codecontests, bytedance-contests, gretel-sql, magicoder, stackexchange-so, gooaq")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples per dataset (for quick testing)")
    parser.add_argument("--include-text", action="store_true",
                        help="Include text datasets (gooaq, msmarco) to prevent forgetting English")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--fp16", action="store_true",
                        help="Use mixed precision (fp16) for training - enables larger batches")
    parser.add_argument("--max-samples-per-lang", type=int, default=None)

    # DeepSpeed arguments
    parser.add_argument("--deepspeed", type=str, default=None,
                        help="Path to DeepSpeed config JSON")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Local rank for distributed training (set by deepspeed)")
    parser.add_argument("--deepspeed_config", type=str, default=None,
                        help="DeepSpeed config (alias for --deepspeed)")
    parser.add_argument("--ddp", action="store_true",
                        help="Use PyTorch DDP (simpler alternative to DeepSpeed)")

    # Loss arguments
    parser.add_argument("--contrastive-weight", type=float, default=1.0)
    parser.add_argument("--similarity-weight", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.05)

    # Output arguments
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--version", type=str, default="0.0.1")

    # Recovery arguments (for power outages, crashes)
    parser.add_argument("--recover", action="store_true",
                        help="Resume from recovery.pt checkpoint")
    parser.add_argument("--recovery-save-steps", type=int, default=500,
                        help="Save recovery checkpoint every N steps (default: 500)")

    # Validate-only mode (spawned as subprocess for async CPU validation)
    parser.add_argument("--validate-only", type=str, default=None,
                        help="Path to checkpoint for validation-only mode (runs on CPU)")
    parser.add_argument("--val-output", type=str, default=None,
                        help="Output JSON path for validation results")
    parser.add_argument("--val-epoch", type=int, default=0,
                        help="Epoch number for validation results")
    parser.add_argument("--val-samples", type=int, default=5000,
                        help="Number of validation samples")
    parser.add_argument("--validate-device", type=str, default="cpu",
                        help="Device for validation-only mode (default: cpu)")

    # NOTE: We use HuggingFace training datasets - NOT CoIR test data!
    # CoIR evaluation happens only at the END via eval_coir.py

    args = parser.parse_args()

    # === VALIDATE-ONLY MODE ===
    # Runs validation on CPU in subprocess (spawned by training process)
    if args.validate_only:
        run_validation_only(args)
        return

    # Handle DeepSpeed config alias
    if args.deepspeed_config and not args.deepspeed:
        args.deepspeed = args.deepspeed_config

    # DeepSpeed setup
    use_deepspeed = args.deepspeed is not None
    use_ddp = args.ddp
    local_rank = args.local_rank

    if use_deepspeed:
        import deepspeed  # Fail here if not installed

        # Initialize distributed
        deepspeed.init_distributed()
        local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        is_main_process = (local_rank == 0)
        print(f"[Rank {local_rank}] DeepSpeed initialized, device: {device}")
    elif use_ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        # torchrun sets these environment variables
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))

        # Initialize distributed (30 min timeout for large dataset loading)
        from datetime import timedelta
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        is_main_process = (local_rank == 0)
        if is_main_process:
            print(f"DDP initialized: {world_size} GPUs")
        print(f"[Rank {local_rank}] DDP device: {device}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main_process = True
        print(f"Using device: {device}")

    output_path = Path(args.output_dir) / args.version
    if is_main_process:
        output_path.mkdir(parents=True, exist_ok=True)

    # Load config from recovery checkpoint if --recover flag is set
    # This ensures model architecture args match the original training run
    config_path = output_path / "config.json"
    if args.recover and config_path.exists():
        with open(config_path) as f:
            saved_config = json.load(f)
        # Restore critical model architecture args
        critical_args = ["encoder", "fsq_levels", "fsq_dim", "pooling", "dim_scale", "level_scale", "use_layernorm"]
        for arg_name in critical_args:
            if arg_name in saved_config:
                old_val = getattr(args, arg_name, None)
                new_val = saved_config[arg_name]
                if old_val != new_val:
                    if is_main_process:
                        print(f"  Recovery: restoring {arg_name}={new_val} (was {old_val})")
                    setattr(args, arg_name, new_val)

    # Save config (only main process)
    if is_main_process:
        with open(output_path / "config.json", "w") as f:
            json.dump(vars(args), f, indent=2)

    # Load tokenizer
    tokenizer = load_tokenizer(args.encoder)

    # Create dataset from HuggingFace (NOT CoIR test data!)
    print("Loading training data from HuggingFace...")

    # Mix code + text to prevent forgetting English understanding
    dataset = CodeRetrievalDataset(
        datasets=args.datasets,
        max_samples=args.max_samples,
        include_text=args.include_text,
        local_rank=local_rank,
    )

    if len(dataset) == 0:
        print("ERROR: No training data loaded!")
        return

    # Split into train/val (90/10)
    n_val = min(len(dataset) // 10, 5000)
    n_train = len(dataset) - n_val

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=lambda b: collate_fn(b, tokenizer),
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=lambda b: collate_fn(b, tokenizer),
        pin_memory=True,
    )

    # Create model
    if is_main_process:
        print("Creating model...")
    model = CodeT5PlusFSQ(
        model_name=args.encoder,
        fsq_levels=args.fsq_levels,
        fsq_dim=args.fsq_dim,
        freeze_encoder=args.freeze_encoder,
        use_layernorm=args.use_layernorm,
        init_dim_scale=args.dim_scale,
        init_level_scale=args.level_scale,
        pooling=args.pooling,
    )
    if is_main_process:
        print(f"Encoder: {args.encoder}")
        print(f"Pooling: {model.pooling}")
        print(f"Encoder dim: {model.encoder_dim}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main_process:
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    # DeepSpeed or standard training setup
    train_sampler = None  # Will be set for DDP
    if use_deepspeed:
        # Load DeepSpeed config
        with open(args.deepspeed, 'r') as f:
            ds_config = json.load(f)

        # Set "auto" values explicitly to avoid DeepSpeed hangs
        num_gpus = torch.cuda.device_count()
        gradient_accumulation = args.gradient_accumulation
        micro_batch = args.batch_size // num_gpus // gradient_accumulation
        ds_config["train_batch_size"] = args.batch_size
        ds_config["train_micro_batch_size_per_gpu"] = micro_batch
        ds_config["gradient_accumulation_steps"] = gradient_accumulation
        if "optimizer" in ds_config and "params" in ds_config["optimizer"]:
            ds_config["optimizer"]["params"]["lr"] = args.lr
        if "scheduler" in ds_config and "params" in ds_config["scheduler"]:
            total_steps = len(train_dataset) // args.batch_size * args.epochs
            warmup_steps = int(total_steps * 0.1)
            ds_config["scheduler"]["params"]["warmup_max_lr"] = args.lr
            ds_config["scheduler"]["params"]["warmup_num_steps"] = warmup_steps

        # Let DeepSpeed create and manage the optimizer (not us!)
        # This ensures proper parameter partitioning for ZeRO
        if is_main_process:
            lr_str = ds_config.get('optimizer', {}).get('params', {}).get('lr', args.lr)
            print(f"DeepSpeed config: batch={ds_config['train_batch_size']}, "
                  f"micro={ds_config['train_micro_batch_size_per_gpu']}, "
                  f"accum={ds_config['gradient_accumulation_steps']}, "
                  f"lr={lr_str}")
        model_engine, optimizer, train_loader_ds, scheduler = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            training_data=train_dataset,
            config=ds_config,
            collate_fn=lambda b: collate_fn(b, tokenizer),
        )
        train_loader = train_loader_ds  # Use DeepSpeed's distributed loader
        scaler = None  # DeepSpeed handles fp16 internally
        if is_main_process:
            print(f"DeepSpeed initialized with ZeRO stage {ds_config.get('zero_optimization', {}).get('stage', 0)}")
    elif use_ddp:
        # DDP setup
        model = model.to(device)
        model = DDP(model, device_ids=[local_rank])

        # Create distributed sampler for train loader
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size // world_size,  # Per-GPU batch size
            sampler=train_sampler,
            num_workers=4,
            collate_fn=lambda b: collate_fn(b, tokenizer),
            pin_memory=True,
        )

        # Create optimizer
        optimizer = AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        # Create scheduler
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=args.epochs * len(train_loader),
            eta_min=1e-6,
        )

        # Create GradScaler for fp16
        scaler = GradScaler(enabled=args.fp16)
        if is_main_process and args.fp16:
            print("Mixed precision (fp16) enabled")
        if is_main_process:
            print(f"DDP training with {world_size} GPUs, per-GPU batch={args.batch_size // world_size}")
    else:
        model = model.to(device)

        # Create optimizer
        optimizer = AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        # Create scheduler
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=args.epochs * len(train_loader),
            eta_min=1e-6,
        )

        # Create GradScaler for fp16
        scaler = GradScaler(enabled=args.fp16)
        if args.fp16:
            print("Mixed precision (fp16) enabled")

    # Create loss function
    loss_fn = FSQLoss(
        contrastive_weight=args.contrastive_weight,
        similarity_weight=args.similarity_weight,
        temperature=args.temperature,
    )

    # Recovery checkpoint path
    recovery_path = output_path / "recovery.pt"
    start_epoch = 1
    best_mrr = 0
    history = []

    # Load from recovery checkpoint if --recover flag is set
    start_step = 0  # Step to resume from within epoch
    if args.recover and recovery_path.exists():
        if is_main_process:
            print(f"\n{'='*60}")
            print(f"RECOVERING from {recovery_path}")
            print(f"{'='*60}")

        checkpoint = torch.load(recovery_path, map_location=device)

        # For DeepSpeed: check if we have a DeepSpeed checkpoint to load
        ds_ckpt_dir = output_path / f"recovery_ds"
        if use_deepspeed and ds_ckpt_dir.exists():
            import torch.distributed as dist
            # Barrier before load - ensure all ranks are ready
            dist.barrier()
            # Load DeepSpeed checkpoint (includes optimizer, scheduler, etc.)
            _, client_state = model_engine.load_checkpoint(str(ds_ckpt_dir))
            # Barrier after load - ensure all ranks complete
            dist.barrier()
            if client_state:
                start_epoch = client_state.get("epoch", 1)
                start_step = client_state.get("step", 0)
                best_mrr = client_state.get("best_mrr", 0)
                history = client_state.get("history", [])
            else:
                # Fallback to recovery.pt metadata
                start_epoch = checkpoint.get("epoch", 1)
                start_step = checkpoint.get("step", 0)
                best_mrr = checkpoint.get("best_mrr", 0)
                history = checkpoint.get("history", [])
            if is_main_process:
                print(f"  Loaded DeepSpeed checkpoint from {ds_ckpt_dir}")
        else:
            # Load model weights manually (non-DeepSpeed or no DS checkpoint)
            if use_deepspeed:
                import torch.distributed as dist
                model_engine.module.load_state_dict(checkpoint["model_state_dict"])

                # Load optimizer state shards if available (all ranks participate)
                if "optimizer_state_shards" in checkpoint:
                    world_size = checkpoint.get("world_size", dist.get_world_size())
                    if world_size == dist.get_world_size():
                        # Scatter optimizer shards from rank 0 to each rank
                        if is_main_process:
                            scatter_list = checkpoint["optimizer_state_shards"]
                        else:
                            scatter_list = None
                        local_optimizer_state = [None]
                        dist.scatter_object_list(local_optimizer_state, scatter_list, src=0)
                        model_engine.optimizer.load_state_dict(local_optimizer_state[0])
                        if is_main_process:
                            print(f"  Loaded optimizer state shards from recovery.pt")
                    else:
                        if is_main_process:
                            print(f"  WARNING: world_size mismatch ({world_size} vs {dist.get_world_size()}), skipping optimizer restore")
                # Barrier to sync all ranks after load
                dist.barrier()
            else:
                model.load_state_dict(checkpoint["model_state_dict"])

            # Load optimizer state (non-DeepSpeed only)
            if not use_deepspeed and "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

            # Load scheduler state (non-DeepSpeed only)
            if not use_deepspeed and "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            # Load training state
            start_epoch = checkpoint.get("epoch", 1)
            start_step = checkpoint.get("step", 0)
            best_mrr = checkpoint.get("best_mrr", 0)
            history = checkpoint.get("history", [])

        # If step > 0, we resume mid-epoch; otherwise start next epoch
        # For backwards compatibility: old checkpoints without epoch_complete field
        # were only saved at end of epoch, so treat missing epoch_complete as True
        epoch_complete = checkpoint.get("epoch_complete", None)
        if epoch_complete is None and start_step == 0:
            # Old checkpoint format - assume epoch was complete
            epoch_complete = True
        if start_step == 0 and epoch_complete:
            start_epoch += 1  # Epoch was complete, start next

        if is_main_process:
            print(f"  Resuming from epoch {start_epoch}, step {start_step}")
            print(f"  Best MRR so far: {best_mrr:.4f}")
            print(f"  History entries: {len(history)}")
    elif args.recover:
        if is_main_process:
            print(f"WARNING: --recover specified but {recovery_path} not found. Starting fresh.")

    def save_recovery(epoch, step, model_to_save, optimizer_to_save, scheduler_to_save, epoch_complete=False):
        """Save recovery checkpoint with model + optimizer state."""
        # For DeepSpeed, ALL ranks must participate in save operations
        if use_deepspeed:
            import torch.distributed as dist

            # Barrier before save - ensure all ranks are ready
            dist.barrier()

            ds_ckpt_dir = output_path / "recovery_ds"
            client_state = {
                "epoch": epoch,
                "step": step,
                "best_mrr": best_mrr,
                "history": history,
                "epoch_complete": epoch_complete,
            }
            # All ranks must call save_checkpoint together
            model_engine.save_checkpoint(str(ds_ckpt_dir), client_state=client_state)

            # Get local optimizer shard for redundant saving
            local_optimizer_state = model_engine.optimizer.state_dict()

            # Gather optimizer states from all ranks to rank 0
            world_size = dist.get_world_size()
            if is_main_process:
                gathered_optimizer_states = [None for _ in range(world_size)]
            else:
                gathered_optimizer_states = None
            dist.gather_object(local_optimizer_state, gathered_optimizer_states, dst=0)

            # Barrier after gather - ensure all ranks complete before continuing
            dist.barrier()

            if is_main_process:
                print(f"  DeepSpeed recovery saved: {ds_ckpt_dir} (epoch {epoch}, step {step})")

                # Save recovery.pt with gathered optimizer state
                recovery_data = {
                    "epoch": epoch,
                    "step": step,
                    "epoch_complete": epoch_complete,
                    "model_state_dict": model_to_save.state_dict(),
                    "best_mrr": best_mrr,
                    "history": history,
                    "optimizer_state_shards": gathered_optimizer_states,  # All 4 shards
                    "world_size": world_size,
                }
                torch.save(recovery_data, recovery_path)
                print(f"  Recovery checkpoint saved: {recovery_path} (epoch {epoch}, step {step}, optimizer: {world_size} shards)")

            # Final barrier - ensure rank 0 finishes saving before others continue
            dist.barrier()
            return

        # Non-DeepSpeed path (single GPU)
        if not is_main_process:
            return

        recovery_data = {
            "epoch": epoch,
            "step": step,
            "epoch_complete": epoch_complete,
            "model_state_dict": model_to_save.state_dict(),
            "best_mrr": best_mrr,
            "history": history,
        }

        # Save optimizer/scheduler for non-DeepSpeed
        if optimizer_to_save is not None:
            recovery_data["optimizer_state_dict"] = optimizer_to_save.state_dict()
        if scheduler_to_save is not None:
            recovery_data["scheduler_state_dict"] = scheduler_to_save.state_dict()

        torch.save(recovery_data, recovery_path)
        print(f"  Recovery checkpoint saved: {recovery_path} (epoch {epoch}, step {step})")

    # Track training state for signal handler
    training_state = {
        "epoch": start_epoch,
        "step": 0,
        "interrupted": False,
    }

    # Track mini_coir validation results for progress display
    mini_coir_state = {
        "latest_mrr": None,
        "latest_step": None,
        "latest_epoch": None,
        "status": "waiting",
    }

    def check_mini_coir_results():
        """Check for new mini_coir validation results."""
        # Look for step-level results first (most recent)
        import glob as glob_module
        step_results = sorted(glob_module.glob(str(output_path / "mini_coir_e*_s*.json")))
        if step_results:
            # Parse most recent step result
            latest = step_results[-1]
            try:
                with open(latest) as f:
                    data = json.load(f)
                mrr = data.get("avg_mrr", 0)
                ep = data.get("epoch", 0)
                st = data.get("step", 0)
                mini_coir_state["latest_mrr"] = mrr
                mini_coir_state["latest_epoch"] = ep
                mini_coir_state["latest_step"] = st
                mini_coir_state["status"] = f"MRR:{mrr:.4f}@e{ep}s{st}"
            except:
                pass
            return

        # Fall back to epoch-level results
        epoch_results = sorted(glob_module.glob(str(output_path / "mini_coir_epoch_*.json")))
        if epoch_results:
            latest = epoch_results[-1]
            try:
                with open(latest) as f:
                    data = json.load(f)
                mrr = data.get("avg_mrr", 0)
                ep = data.get("epoch", 0)
                mini_coir_state["latest_mrr"] = mrr
                mini_coir_state["latest_epoch"] = ep
                mini_coir_state["latest_step"] = 0
                mini_coir_state["status"] = f"MRR:{mrr:.4f}@e{ep}"
            except:
                pass

    def sigint_handler(signum, frame):
        """Handle Ctrl+C by saving recovery checkpoint before exit."""
        if training_state["interrupted"]:
            # Second Ctrl+C - force exit
            if is_main_process:
                print("\n\nForce exit requested. Exiting without saving.")
            sys.exit(1)

        training_state["interrupted"] = True
        if is_main_process:
            print(f"\n\n{'='*60}")
            print("SIGINT received - saving recovery checkpoint...")
            print(f"{'='*60}")

        # Get model for saving
        if use_deepspeed:
            model_to_save = model_engine.module
            opt_to_save = None  # DeepSpeed manages optimizer
            sched_to_save = None
        elif use_ddp:
            model_to_save = model.module
            opt_to_save = optimizer
            sched_to_save = scheduler
        else:
            model_to_save = model
            opt_to_save = optimizer
            sched_to_save = scheduler

        # Save recovery checkpoint
        save_recovery(
            training_state["epoch"],
            training_state["step"],
            model_to_save,
            opt_to_save,
            sched_to_save,
            epoch_complete=False
        )

        if is_main_process:
            print(f"Recovery checkpoint saved at epoch {training_state['epoch']}, step {training_state['step']}")
            print("Exiting gracefully.")
        sys.exit(0)

    # Register signal handler
    signal.signal(signal.SIGINT, sigint_handler)
    signal.signal(signal.SIGTERM, sigint_handler)

    # Training loop
    for epoch in range(start_epoch, args.epochs + 1):
        # Update training state for signal handler
        training_state["epoch"] = epoch
        training_state["step"] = 0

        if is_main_process:
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{args.epochs}")
            print(f"{'='*60}")

        # Set epoch for DDP sampler (ensures different shuffling per epoch)
        if use_ddp:
            train_sampler.set_epoch(epoch)

        # Determine start step for this epoch (only applies on first epoch after resume)
        epoch_start_step = start_step if epoch == start_epoch else 0

        # Create save callback for mid-epoch checkpoints
        def mid_epoch_save(ep, st):
            # Update training state for signal handler
            training_state["epoch"] = ep
            training_state["step"] = st
            if use_deepspeed:
                val_model_for_save = model_engine.module
            elif use_ddp:
                val_model_for_save = model.module
            else:
                val_model_for_save = model
            save_recovery(ep, st, val_model_for_save, optimizer if not use_deepspeed else None, scheduler if not use_deepspeed else None, epoch_complete=False)

            # Spawn async mini_coir validation (only on main process)
            if is_main_process:
                try:
                    val_output = output_path / f"mini_coir_e{ep}_s{st}.json"
                    val_log = output_path / f"mini_coir_e{ep}_s{st}.log"

                    # Get resolved pooling from model (not args.pooling which may be 'auto')
                    resolved_pooling = val_model_for_save.pooling

                    val_cmd = [
                        sys.executable, "mini_coir.py",
                        "--validate", str(recovery_path),
                        "--output-json", str(val_output),
                        "--epoch", str(ep),
                        "--step", str(st),
                        "--fsq-levels", str(args.fsq_levels),
                        "--fsq-dim", str(args.fsq_dim),
                        "--encoder", args.encoder,
                        "--pooling", resolved_pooling,
                        "--device", "cpu",
                    ]

                    # Verify encoder arg is set correctly before spawning
                    encoder_in_cmd = val_cmd[val_cmd.index('--encoder') + 1]
                    if args.encoder != encoder_in_cmd:
                        print(f"  WARNING: Encoder mismatch! args.encoder={args.encoder}, val_cmd has {encoder_in_cmd}")

                    with open(val_log, "w") as log_file:
                        # Log the command for debugging
                        log_file.write(f"# Command: {' '.join(val_cmd)}\n")
                        log_file.write(f"# args.encoder={args.encoder}\n\n")
                        subprocess.Popen(
                            val_cmd,
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            cwd=str(Path(__file__).parent),
                        )
                except Exception as e:
                    print(f"  WARNING: Failed to spawn mini_coir: {e}")

        # Train (use DeepSpeed training function if enabled)
        if use_deepspeed:
            train_metrics = train_epoch_deepspeed(
                model_engine, train_loader, loss_fn, epoch,
                local_rank=local_rank,
                start_step=epoch_start_step,
                save_callback=mid_epoch_save,
                save_interval_steps=args.recovery_save_steps,
                mini_coir_state=mini_coir_state,
                check_results_callback=check_mini_coir_results,
            )
        else:
            train_metrics = train_epoch(
                model, train_loader, optimizer, loss_fn, device, epoch,
                gradient_accumulation_steps=args.gradient_accumulation,
                scaler=scaler if args.fp16 else None,
                start_step=epoch_start_step,
                save_callback=mid_epoch_save,
                save_interval_steps=args.recovery_save_steps,
                mini_coir_state=mini_coir_state,
                check_results_callback=check_mini_coir_results,
            )
            scheduler.step()

        # === SAVE CHECKPOINTS ===
        # Always save checkpoint BEFORE any validation attempt

        # 1. Save recovery checkpoint (model weights for async validation)
        # Get unwrapped model (DeepSpeed and DDP both use .module)
        if use_deepspeed:
            val_model_for_save = model_engine.module
        elif use_ddp:
            val_model_for_save = model.module
        else:
            val_model_for_save = model
        # For DDP/DeepSpeed: save optimizer and scheduler for recovery
        # (DeepSpeed manages its own optimizer, so None there)
        save_opt = None if use_deepspeed else optimizer
        save_sched = None if use_deepspeed else scheduler
        save_recovery(epoch, 0, val_model_for_save, save_opt, save_sched, epoch_complete=True)

        # 2. Sync before checkpoint save (all ranks must participate)
        if use_deepspeed or use_ddp:
            import torch.distributed as dist
            dist.barrier()

        # 3. Save DeepSpeed/PyTorch checkpoint
        if use_deepspeed:
            ckpt_dir = output_path / f"epoch_{epoch}"
            model_engine.save_checkpoint(str(ckpt_dir))
            dist.barrier()  # Ensure all ranks complete save
            if is_main_process:
                print(f"DeepSpeed checkpoint saved to {ckpt_dir}")
        elif is_main_process:
            save_checkpoint(val_model_for_save, optimizer, epoch, {"train_loss": train_metrics["loss"]}, output_path)

        # 4. Sync after checkpoint save for DDP
        if use_ddp:
            import torch.distributed as dist
            dist.barrier()

        # 5. Save model weights for inference/validation (non-sharded)
        if is_main_process:
            state_dict = val_model_for_save.state_dict()
            epoch_model_path = output_path / f"model_epoch_{epoch}.pt"
            torch.save(state_dict, epoch_model_path)
            print(f"Model weights saved to {epoch_model_path}")

        # === SPAWN ASYNC MINI-COIR VALIDATION ===
        # Uses pre-embedded mini-CoIR for fast validation (~seconds vs ~hours)
        # Runs on GPU since only FSQ head runs (embeddings pre-computed)
        if is_main_process:
            try:
                val_output = output_path / f"mini_coir_epoch_{epoch}.json"
                val_log = output_path / f"mini_coir_epoch_{epoch}.log"

                # Get resolved pooling from model (not args.pooling which may be 'auto')
                resolved_pooling = val_model_for_save.pooling

                # Build mini-CoIR validation command
                val_cmd = [
                    sys.executable, "mini_coir.py",
                    "--validate", str(epoch_model_path),
                    "--output-json", str(val_output),
                    "--epoch", str(epoch),
                    "--fsq-levels", str(args.fsq_levels),
                    "--fsq-dim", str(args.fsq_dim),
                    "--encoder", args.encoder,
                    "--pooling", resolved_pooling,
                    "--device", "cuda",  # Fast - only FSQ head runs
                ]

                with open(val_log, "w") as log_file:
                    proc = subprocess.Popen(
                        val_cmd,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        cwd=str(Path(__file__).parent),
                    )
                print(f"  Mini-CoIR validation spawned (PID {proc.pid}) -> {val_output}")
            except Exception as e:
                print(f"  WARNING: Failed to spawn mini-CoIR validation: {e}")

        # === CHECK PREVIOUS VALIDATION RESULTS ===
        if is_main_process:
            val_status = []
            for ep in range(1, epoch + 1):
                ep_result = output_path / f"mini_coir_epoch_{ep}.json"
                if ep_result.exists():
                    try:
                        with open(ep_result) as f:
                            data = json.load(f)
                        mrr = data.get("avg_mrr", 0)
                        val_status.append(f"E{ep}:{mrr:.4f}")
                    except:
                        val_status.append(f"E{ep}:err")
                else:
                    val_status.append(f"E{ep}:...")
            if val_status:
                print(f"  Val Status: [{' | '.join(val_status)}]")

        # Log training progress
        if is_main_process:
            metrics = {"epoch": epoch, "train_loss": train_metrics["loss"]}
            history.append(metrics)
            print(f"\nEpoch {epoch} - Train Loss: {train_metrics['loss']:.4f}")

            with open(output_path / "history.json", "w") as f:
                json.dump(history, f, indent=2)

        # Sync all processes at end of epoch
        if use_deepspeed:
            torch.distributed.barrier()

    print(f"\nTraining complete! Best MRR: {best_mrr:.4f}")
    print(f"Checkpoints saved to: {output_path}")

    # Cleanup GPU memory before eval
    del model, optimizer, scheduler, train_loader, val_loader
    torch.cuda.empty_cache()

    # Full CoIR evaluation on best checkpoint
    print("\n" + "=" * 60)
    print("Running FULL CoIR evaluation on best checkpoint...")
    print("=" * 60)

    best_checkpoint = output_path / "best_model.pt"
    if best_checkpoint.exists():
        eval_cmd = [
            sys.executable, "eval_coir.py",
            "--checkpoint", str(best_checkpoint),
            "--output-dir", f"results/{args.version}",
            "--model-name", args.version,
            "--fsq-levels", str(args.fsq_levels),
            "--fsq-dim", str(args.fsq_dim),
            "--batch-size", "64",
        ]
        print(f"Running: {' '.join(eval_cmd)}")
        subprocess.run(eval_cmd, cwd=str(Path(__file__).parent))
    else:
        print(f"WARNING: Best checkpoint not found at {best_checkpoint}")


if __name__ == "__main__":
    main()
