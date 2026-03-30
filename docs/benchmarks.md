# Code Information Retrieval Benchmarks: Comprehensive Inventory

This document provides an exhaustive inventory of benchmarks for code information retrieval, organized by type and applicability to our FSQ research.

## Quick Reference: CodeT5+ Language Coverage

CodeT5+ supports **9 languages**: Python, Java, JavaScript, Go, Ruby, PHP, C, C++, C#

---

## 1. CoIR Benchmark (ACL 2025)

**The definitive code retrieval benchmark as of 2025.** Integrated into MTEB. Surpassed CodeSearchNet in downloads (Sep 2024).

- **Paper**: [arXiv:2407.02883](https://arxiv.org/abs/2407.02883)
- **GitHub**: [CoIR-team/coir](https://github.com/CoIR-team/coir)
- **HuggingFace**: [CoIR-Retrieval](https://huggingface.co/CoIR-Retrieval)
- **Metric**: NDCG@10 (preferred over MRR for ranking quality)

### 10 Datasets in CoIR (Detailed)

| Dataset | Source | Task Type | Languages | Train/Test | Avg Query Len | Corpus Size | CodeT5+ Compatible? |
|---------|--------|-----------|-----------|------------|---------------|-------------|---------------------|
| **codesearchnet** | GitHub | Code-to-Text | Go, Java, JS, PHP, Py, Ruby | 905K/53K | ~100 tok | 1M+ | **YES** (all 6) |
| **codesearchnet-ccr** | GitHub (modified) | Code-to-Code | Same as above | 905K/53K | ~113 tok | 1M+ | **YES** (all 6) |
| **cosqa** | Web queries (Bing) | Text-to-Code | Python | 19K/500 | 37 tok | 6.3K | **YES** |
| **apps** | Codewars, AtCoder, etc. | Code Contest | Python | 5K/3.8K | ~600 tok | 3.8K | **YES** |
| **codetrans-dl** | DL frameworks | Code-to-Code | Python | 564/180 | ~300 tok | 816 | **YES** |
| **codetrans-contest** | Contest problems | Code-to-Code | C++, Python | 561/446 | ~400 tok | 1.2K | **YES** (both) |
| **stackoverflow-qa** | StackOverflow | Hybrid Q&A | Multiple | 13K/2K | ~1K tok | 5K | **YES** (Python-heavy) |
| **codefeedback-st** | LLM-generated | Single-turn QA | HTML,C,CSS,SQL,JS,Py,Shell,Ruby,Rust,Swift | 125K/31K | ~800 tok | 31K | **PARTIAL** (6/10 langs) |
| **codefeedback-mt** | LLM-generated | Multi-turn QA | Multiple | 53K/13K | 4.4K tok | 13K | **PARTIAL** |
| **synthetic-text2sql** | Gretel Navigator | Text-to-SQL | SQL | 100K/6K | ~50 tok | 106K | **NO** (SQL not in CodeT5+) |

### CoIR: 4 Main Task Types → 8 Sub-Tasks

| Main Category | Sub-Task | Dataset(s) | Description |
|---------------|----------|------------|-------------|
| **Text-to-Code** | Code Contest Retrieval | APPS | Find solution code for contest problem |
| | Web Query to Code | CosQA | Real Bing queries → Python functions |
| | Text-to-SQL | Synthetic Text2SQL | NL → SQL queries |
| **Code-to-Text** | Code Summary Retrieval | CodeSearchNet | Code → docstring/comment |
| **Code-to-Code** | Code Context Retrieval | CodeSearchNet-CCR | Find related code snippets |
| | Similar Code Retrieval | CodeTransOcean-DL, Contest | Cross-language/framework translation |
| **Hybrid** | Single-turn Code QA | StackOverflow, CodeFeedback-ST | Q&A with mixed code/text |
| | Multi-turn Code QA | CodeFeedback-MT | Conversational code assistance |

### Recommended CoIR Subset for FSQ Paper

```python
# Fully compatible with CodeT5+ (9 languages)
COIR_FULL_COMPAT = [
    "codesearchnet",      # 1M+ docs, 6 languages - PRIMARY
    "codesearchnet-ccr",  # Code-to-code variant
    "cosqa",              # Real web queries, harder than CSN
    "apps",               # Competitive programming (Python)
    "codetrans-dl",       # DL framework translation (small but clean)
    "codetrans-contest",  # C++/Python contest code
    "stackoverflow-qa",   # Real Q&A data
]

# Partially compatible (some languages outside CodeT5+)
COIR_PARTIAL = [
    "codefeedback-st",    # 6/10 languages compatible
    "codefeedback-mt",    # Similar coverage
]

# Not applicable
COIR_SKIP = [
    "synthetic-text2sql", # SQL not in CodeT5+
]
```

### CoIR Evaluation Priority

| Priority | Dataset | Why |
|----------|---------|-----|
| **P0** | codesearchnet | Industry standard, enables comparison |
| **P0** | cosqa | Real queries, harder benchmark |
| **P1** | apps | Tests long-context retrieval |
| **P1** | codesearchnet-ccr | Code-to-code (different task) |
| **P2** | stackoverflow-qa | Real-world Q&A |
| **P2** | codefeedback-st | Large scale, diverse |
| **P3** | codetrans-* | Small but interesting |

---

## 2. CodeSearchNet (CSN)

**The classic benchmark.** Still widely used but showing age (data contamination concerns).

- **Paper**: [arXiv:1909.09436](https://arxiv.org/abs/1909.09436)
- **GitHub**: [github/CodeSearchNet](https://github.com/github/CodeSearchNet)
- **Metric**: MRR (Mean Reciprocal Rank)

### Dataset Statistics

| Language | Functions | Queries (Test) | In CodeT5+? |
|----------|-----------|----------------|-------------|
| Python | 457,461 | 14,918 | YES |
| JavaScript | 123,889 | 6,483 | YES |
| Go | 317,832 | 14,291 | YES |
| Java | 496,688 | 10,955 | YES |
| Ruby | 54,837 | 2,279 | YES |
| PHP | 578,118 | 14,014 | YES |
| **Total** | **2,028,825** | **62,940** | **ALL 6** |

### CSN Variants

| Variant | Description | Use Case |
|---------|-------------|----------|
| CSN (original) | Docstring-to-code pairs | Standard eval |
| CSN AdvTest | Identifiers renamed/obfuscated | Generalization test |
| CSN-CCR | Code context retrieval | Code-to-code |

---

## 3. CodeXGLUE

**Microsoft's comprehensive code intelligence benchmark.** 14 datasets, 10 tasks.

- **Paper**: [arXiv:2102.04664](https://arxiv.org/abs/2102.04664)
- **GitHub**: [microsoft/CodeXGLUE](https://github.com/microsoft/CodeXGLUE)

### Retrieval-Relevant Tasks

| Task | Dataset | Description | Applicable? |
|------|---------|-------------|-------------|
| **NL Code Search** | CSN + AdvTest | Text-to-code retrieval | **YES** |
| **Clone Detection** | BigCloneBench | Binary: are two snippets clones? | **YES** |
| **Clone Detection** | POJ-104 | Retrieval: find similar code | **YES** |
| Defect Detection | Devign | Binary classification | Tangential |
| Code Completion | py150, GitHub Java | Next token prediction | No |
| Code Repair | Bugs2Fix | Fix buggy code | No |
| Code Translation | CodeTrans | Cross-language translation | Partial |

### BigCloneBench Statistics
- 6M+ true clone pairs
- 260k false clone pairs
- 10 functionality types
- Language: Java

### POJ-104 Statistics
- 104 algorithm problems
- 500 solutions each
- Language: C/C++
- Task: Retrieve functionally similar code

---

## 4. Other Important Benchmarks

### CoSQA / CoSQA+

- **Source**: Microsoft Bing search logs
- **Size**: 20,604 labeled (query, code) pairs
- **Language**: Python only
- **Paper**: [arXiv:2105.13239](https://arxiv.org/abs/2105.13239) (CoSQA)
- **Paper**: [arXiv:2406.11589](https://arxiv.org/abs/2406.11589) (CoSQA+)

CoSQA+ adds test-driven verification (93.9% accuracy on executable tests).

### StaQC

- **Source**: Stack Overflow (automatically mined)
- **Size**: Large-scale
- **Languages**: Python, SQL
- **Quality**: Variable (automated extraction)
- **Paper**: [Yao et al., 2018](https://www.researchgate.net/publication/324056064)

### CoNaLa

- **Source**: Stack Overflow
- **Task**: NL intent → Python snippet
- **Size**: ~2,800 manually curated
- **Use**: Code generation + retrieval

### SO-DS (Stack Overflow Data Science)

- **Focus**: Data science code snippets
- **Language**: Python
- **Domain**: pandas, numpy, sklearn, etc.

### CodeRAG-Bench (2024)

- **Paper**: [arXiv:2406.14497](https://arxiv.org/abs/2406.14497)
- **Focus**: Retrieval-augmented code generation
- **Categories**: Basic programming, open-domain, repository-level

### CoQuIR (2025)

- **Paper**: [arXiv:2506.11066](https://arxiv.org/abs/2506.11066)
- **Focus**: Code quality-aware retrieval
- **Dimensions**: Correctness, efficiency, security, maintainability
- **Size**: 42,725 queries, 134,907 code snippets
- **Languages**: 11 programming languages

---

## 5. Benchmark Wishlist for Paper

### Tier 1: Must Include (Primary Results)

| Benchmark | Task | Why |
|-----------|------|-----|
| CodeSearchNet (all 6 langs) | Text-to-Code | Industry standard, direct comparison |
| CoIR (full suite) | Multiple | State-of-the-art benchmark, ACL 2025 |
| CSN AdvTest | Text-to-Code | Tests generalization (no identifier leakage) |

### Tier 2: Should Include (Comprehensive)

| Benchmark | Task | Why |
|-----------|------|-----|
| CoSQA | Text-to-Code | Real web queries |
| BigCloneBench | Clone Detection | Different retrieval task |
| POJ-104 | Code-to-Code | Algorithm similarity |
| APPS subset | Code Contest | Complex retrieval |

### Tier 3: Nice to Have (Exhaustive)

| Benchmark | Task | Why |
|-----------|------|-----|
| StaQC | Text-to-Code | Large-scale Stack Overflow |
| CoNaLa | Text-to-Code | High-quality manual annotations |
| CoQuIR | Quality-aware | Novel angle (code quality) |

---

## 6. Evaluation Metrics

### Primary Metrics

| Metric | Formula | Best For |
|--------|---------|----------|
| **NDCG@k** | Normalized DCG | Ranking quality (CoIR standard) |
| **MRR** | 1/rank of first relevant | Single relevant answer (CSN standard) |
| **Recall@k** | Relevant in top-k / total relevant | Coverage |

### Metric Selection by Benchmark

| Benchmark | Primary Metric | Secondary |
|-----------|---------------|-----------|
| CoIR | NDCG@10 | - |
| CodeSearchNet | MRR | R@1, R@10 |
| BigCloneBench | F1, MAP | Precision, Recall |
| POJ-104 | MAP@R | - |

---

## 7. Running Evaluations

### CoIR via MTEB

```python
from mteb import MTEB
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("your-model")
evaluation = MTEB(tasks=["CoIR"])
results = evaluation.run(model)
```

### CoIR Standalone

```python
import coir
from coir.data_loader import get_tasks

tasks = get_tasks(tasks=["codesearchnet", "cosqa", "apps"])
# ... run evaluation
```

### CodeSearchNet MRR

```python
# Using existing eval_coir.py in this repo
python eval_coir.py --version 0.7.0 --tasks codesearchnet
```

---

## 8. Known Limitations & Caveats

### Data Contamination
- CodeSearchNet has been used extensively → many models may have seen test data
- CoIR partially addresses this with new datasets

### Query Simplicity
- CSN queries are docstrings (often too similar to code)
- CoSQA has real web queries (harder, more realistic)

### Language Bias
- Most benchmarks heavily favor Python
- Go, Ruby, PHP are underrepresented in research

### Evaluation Inconsistency
- Different papers use different splits
- Some report per-language, others report average
- Always specify exactly which split/version used

---

## References

1. Li et al. "CoIR: A Comprehensive Benchmark for Code Information Retrieval Models" ACL 2025
2. Husain et al. "CodeSearchNet Challenge" arXiv:1909.09436
3. Lu et al. "CodeXGLUE: A Machine Learning Benchmark Dataset for Code" NeurIPS 2021
4. Huang et al. "CoSQA: 20,000+ Web Queries for Code Search" arXiv:2105.13239
5. Du et al. "CoSQA+: Multi-Choice Code Search Benchmark" arXiv:2406.11589
6. Wang et al. "CodeT5+: Open Code Large Language Models" arXiv:2305.07922
