# CodeT5+ 110M Embedding Model: Complete Benchmark Methodology

Exact replication of Salesforce's official evaluation for apples-to-apples FSQ comparison.

## Model

**Salesforce/codet5p-110m-embedding**
- 110M parameters (encoder from CodeT5+ 220M + projection layer)
- Encoder-only architecture (no decoder reranking)
- 256-dimensional output embeddings
- Contrastive pretraining on code-text pairs
- Supports 9 languages: Python, Java, JavaScript, Go, Ruby, PHP, C, C++, C#

## Complete Benchmark Suite

The official CodeT5+ 110M embedding model is evaluated on **3 benchmarks, 8 test sets**:

### 1. CodeSearchNet (CSN) - 6 Languages

| Language | Corpus | Test Queries | Published MRR |
|----------|--------|--------------|---------------|
| Ruby | 27,570 | 1,261 | 74.51 |
| JavaScript | 64,854 | 3,291 | 69.07 |
| Go | 182,440 | 8,122 | 90.69 |
| Python | 280,310 | 14,918 | 71.55 |
| Java | 180,866 | 10,955 | 71.82 |
| PHP | 241,241 | 12,236 | 67.72 |
| **Total** | **977,281** | **50,783** | **74.23** |

**Task**: Given a natural language query (docstring), retrieve the matching code function.

**Source**: [github/CodeSearchNet](https://github.com/github/CodeSearchNet)

### 2. AdvTest (Adversarial Test)

| Metric | Value |
|--------|-------|
| Train | 251,820 |
| Dev | 9,604 |
| Test | 19,210 |
| **Published MRR** | **40.49** |

**Task**: Same as CSN, but function names and variables are replaced with special tokens to test generalization (no lexical matching cheats).

**Source**: [microsoft/CodeXGLUE/NL-code-search-Adv](https://github.com/microsoft/CodeXGLUE/tree/main/Text-Code/NL-code-search-Adv)

### 3. CosQA (Code Search with Q&A)

| Metric | Value |
|--------|-------|
| Train | 20,604 |
| Dev | 604 |
| Test | 1,046 |
| **Published MRR** | **39.57** |

**Task**: Real user queries from Bing search logs → Python code. Tests real-world query understanding.

**Source**: [microsoft/CodeXGLUE/NL-code-search-WebQuery](https://github.com/microsoft/CodeXGLUE/tree/main/Text-Code/NL-code-search-WebQuery)

## Published Results Summary

From [salesforce/CodeT5 GitHub](https://github.com/salesforce/CodeT5/tree/main/CodeT5%2B):

| Model | CSN Avg | CosQA | AdvTest |
|-------|---------|-------|---------|
| UniXcoder 125M | 49.20 | 43.1 | 29.9 |
| **CodeT5+ 110M embedding** | **74.23** | **39.57** | **40.49** |
| CodeT5+ 220M matching | 75.85 | 51.51 | 42.9 |

## Evaluation Metric: MRR

**Mean Reciprocal Rank**:
```
MRR = (1/|Q|) * Σ (1/rank_i)
```

Where `rank_i` is the position of the first relevant document for query `i`.

- MRR = 1.0 means perfect ranking (correct doc always first)
- MRR = 0.5 means correct doc averages position 2
- Higher is better

## Official Evaluation Script

From [salesforce/CodeT5](https://github.com/salesforce/CodeT5/blob/main/CodeT5%2B/README.md):

```bash
# CodeSearchNet (per language)
python eval_contrast_retrieval.py \
  --model_name Salesforce/codet5p-110m-embedding \
  --lang ruby \
  --max_text_len 64 \
  --max_code_len 360 \
  --batch_size 256

# AdvTest
python eval_contrast_retrieval.py \
  --model_name Salesforce/codet5p-110m-embedding \
  --lang AdvTest \
  --max_text_len 64 \
  --max_code_len 360 \
  --batch_size 256

# CosQA
python eval_contrast_retrieval.py \
  --model_name Salesforce/codet5p-110m-embedding \
  --lang cosqa \
  --max_text_len 64 \
  --max_code_len 360 \
  --batch_size 256
```

### Key Parameters
| Parameter | Value | Description |
|-----------|-------|-------------|
| max_text_len | 64 | Query/docstring token limit |
| max_code_len | 360 | Code snippet token limit |
| batch_size | 256 | Inference batch size |

## Our Evaluation Implementation

### Current: `eval_coir.py`

Supports CodeSearchNet 6 languages via CoIR framework:
```bash
python eval_coir.py \
  --checkpoint checkpoints/v0.7.0/best_model.pt \
  --compare-baseline \
  --tasks CodeSearchNet-python CodeSearchNet-javascript \
         CodeSearchNet-go CodeSearchNet-java \
         CodeSearchNet-ruby CodeSearchNet-php
```

### TODO: Add AdvTest and CosQA

Need to extend `eval_coir.py` or create separate script for:
- AdvTest evaluation
- CosQA evaluation

## Our Baseline Results (RTX 3090)

To be run with `--compare-baseline`:

| Benchmark | Published | Ours | Δ |
|-----------|-----------|------|---|
| CSN-Ruby | 74.51 | TBD | - |
| CSN-JavaScript | 69.07 | TBD | - |
| CSN-Go | 90.69 | TBD | - |
| CSN-Python | 71.55 | TBD | - |
| CSN-Java | 71.82 | TBD | - |
| CSN-PHP | 67.72 | TBD | - |
| **CSN-Avg** | **74.23** | **TBD** | - |
| AdvTest | 40.49 | TBD | - |
| CosQA | 39.57 | TBD | - |

## FSQ Comparison Table

| Model | Dims | Levels | Bytes | CSN MRR | AdvTest | CosQA |
|-------|------|--------|-------|---------|---------|-------|
| CodeT5+ 110M | 256 | float32 | 1024 | 74.23 | 40.49 | 39.57 |
| FSQ 0.7.0 | 256 | 8 | 96 | TBD | TBD | TBD |
| FSQ 0.8.0-int8 | 96 | 256 | 96 | TBD | TBD | TBD |
| FSQ int8-48d | 48 | 256 | 48 | TBD | TBD | TBD |
| FSQ int8-24d | 24 | 256 | 24 | TBD | TBD | TBD |

## Sources

- [CodeT5+ Paper (arXiv:2305.07922)](https://arxiv.org/abs/2305.07922)
- [CodeT5+ GitHub](https://github.com/salesforce/CodeT5/tree/main/CodeT5%2B)
- [HuggingFace Model Card](https://huggingface.co/Salesforce/codet5p-110m-embedding)
- [CodeSearchNet Dataset](https://github.com/github/CodeSearchNet)
- [CodeXGLUE Benchmark](https://github.com/microsoft/CodeXGLUE)
- [CodeXGLUE AdvTest](https://github.com/microsoft/CodeXGLUE/tree/main/Text-Code/NL-code-search-Adv)
- [CodeXGLUE WebQuery/CosQA](https://github.com/microsoft/CodeXGLUE/tree/main/Text-Code/NL-code-search-WebQuery)
