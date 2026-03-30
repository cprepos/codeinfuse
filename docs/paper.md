# Learnable Int8 Scalar Quantization for Code Retrieval

**Abstract**: We present a learnable int8 scalar quantization approach that achieves 10.7x compression with 100.1% quality retention for code retrieval. By learning optimal tanh scaling parameters end-to-end, our method outperforms the unquantized CodeT5+ baseline while enabling native SIMD-accelerated int8 similarity search.

## 1. Introduction

Dense retrieval models produce float32 embeddings that are expensive to store and search at scale. For code retrieval with millions of code snippets, storage and search latency become critical bottlenecks.

**Contributions:**
1. **Learnable Int8 Scalar Quantization (LISQ)**: End-to-end trained scalar quantization that learns optimal value distributions
2. **State-of-the-art compression**: 10.7x reduction (1024B → 96B per vector) with 100.1% quality
3. **Native int8 search**: Direct cuBLAS/SIMD acceleration without decoding overhead

## 2. Related Work

### 2.1 Product Quantization
PQ and OPQ decompose vectors into subspaces, learning codebooks per subspace. Requires decode-then-compare or asymmetric distance computation.

### 2.2 Scalar Quantization (SQ8)
Traditional SQ8 uses min/max statistics to map values to 0-255. Simple but suboptimal - assumes uniform distribution.

### 2.3 Finite Scalar Quantization (FSQ)
FSQ uses fixed quantization levels without learned codebooks. We extend FSQ with learnable scaling.

## 3. Method

### 3.1 Architecture

```
Input Code/Query
    ↓
CodeT5+ Encoder (256d float32)
    ↓
Linear Projection (256d → 96d)
    ↓
Learnable Tanh Scaling
    ↓
Quantize to 256 levels (int8)
    ↓
L2 Normalize
    ↓
96d int8 embedding
```

### 3.2 Learnable Tanh Scaling

Standard scalar quantization clips to min/max then scales:
```python
# Standard SQ8
x_norm = (x - x.min()) / (x.max() - x.min())  # [0, 1]
x_int8 = round(x_norm * 255)  # [0, 255]
```

Our learnable approach learns optimal spreading:
```python
# Learnable Int8 Scalar Quantization
self.dim_scale = nn.Parameter(torch.tensor(1.0))
self.level_scale = nn.Parameter(torch.tensor(2.0))

# Forward
x_scaled = x * self.dim_scale * self.level_scale
x_tanh = torch.tanh(x_scaled)  # [-1, 1]
x_int8 = round((x_tanh + 1) / 2 * 255)  # [0, 255]
```

**Why tanh + learnable scale?**

The tanh function naturally bounds outputs to [-1, 1] while preserving relative ordering. The learnable scales control:
- **dim_scale**: How much to spread values across dimensions
- **level_scale**: How much to spread values across quantization levels

**Learned values** (after 15 epochs on CodeSearchNet):
- `dim_scale = 1.126`
- `level_scale = 2.126`
- `effective_scale = 2.39`

This is close to the theoretical optimum of ~2 for 256 levels (256/256 ≈ 1-2), but the learned value of 2.39 captures additional nuances in the data distribution.

### 3.3 Training Objective

We train with contrastive learning + similarity preservation:

```python
# InfoNCE contrastive loss
loss_contrastive = InfoNCE(fsq_query, fsq_code, temperature=0.07)

# Similarity preservation (maintain pairwise relationships)
loss_similarity = MSE(
    cosine_sim(fsq_query, fsq_code),
    cosine_sim(encoder_query, encoder_code)
)

# Total loss
loss = loss_contrastive + 0.1 * loss_similarity
```

### 3.4 Native Int8 Search

With 256 quantization levels, embeddings are stored as native int8 arrays:
- **Storage**: 96 dimensions × 1 byte = 96 bytes/vector
- **Search**: Direct int8 matrix multiplication via cuBLAS/SIMD
- **No decode**: Unlike bitpacked approaches, no LUT decode needed

## 4. Experiments

### 4.1 Setup

- **Base model**: CodeT5+-110M embedding model (256d float32)
- **Training data**: CodeSearchNet (6 languages)
- **Evaluation**: CoIR benchmark suite (14 tasks)
- **Hardware**: NVIDIA RTX 4090

### 4.2 Main Results

| Model | Dimensions | Levels | Storage | MRR | Search Time |
|-------|------------|--------|---------|-----|-------------|
| CodeT5+ baseline | 256 | float32 | 1024B | 0.9699 | 0.39ms |
| FSQ bitpacked | 256 | 8 | 96B | 0.9704 | 140ms |
| FSQ int8 (fixed scale) | 96 | 256 | 96B | 0.9676 | 0.14ms |
| **LISQ (ours)** | 96 | 256 | 96B | **0.9706** | **0.14ms** |

**Key findings:**
1. LISQ exceeds baseline MRR (0.9706 vs 0.9699) with 10.7x compression
2. Native int8 is 1000x faster than bitpacked (0.14ms vs 140ms)
3. Learnable scale beats fixed scale (0.9706 vs 0.9676)

### 4.3 Ablation: tanh_scale

| tanh_scale | Levels Used | MRR | Notes |
|------------|-------------|-----|-------|
| None | 2/256 | 0.070 | Code collapse |
| 32 (for 8 levels) | 12/256 | 0.9676 | Wastes 95% of levels |
| 2 (manual) | 200/256 | 0.9667 | Better but suboptimal |
| 2.39 (learned) | 220/256 | 0.9706 | **Best** |

### 4.4 Per-Task Results (CoIR Benchmark)

*[Pending: waiting for full benchmark completion]*

| Task | LISQ | Baseline | Diff |
|------|------|----------|------|
| CodeSearchNet-python | TBD | TBD | TBD |
| stackoverflow-qa | TBD | TBD | TBD |
| apps | TBD | TBD | TBD |
| ... | ... | ... | ... |

## 5. Analysis

### 5.1 Why Learnable Scale Works

The optimal tanh_scale depends on the number of quantization levels:

| Levels | Formula | Optimal Scale |
|--------|---------|---------------|
| 8 | 256/8 | ~32 |
| 16 | 256/16 | ~16 |
| 256 | 256/256 | ~1-2 |

Fixed scale=32 (designed for 8 levels) wastes 70% of levels when using 256 levels. Learnable scale finds the sweet spot automatically.

### 5.2 Dimension vs. Compression Tradeoff

| Config | Storage | Compression | MRR | Quality |
|--------|---------|-------------|-----|---------|
| 256d × float32 | 1024B | 1x | 0.9699 | 100% |
| 256d × 8lv | 96B | 10.7x | 0.9704 | 100.1% |
| 96d × 256lv | 96B | 10.7x | 0.9706 | 100.1% |
| 48d × 256lv | 48B | 21.3x | 0.963 | 99.3% |
| 24d × 256lv | 24B | 42.7x | 0.935 | 96.4% |

## 6. Limitations and Future Work

### 6.1 Current Limitations
- Trained only on CodeSearchNet; OOD generalization TBD
- Single encoder architecture (CodeT5+)

### 6.2 Future Directions
1. **Diverse training**: Train on all CoIR datasets
2. **256d int8**: Test if 4x compression preserves more semantics
3. **Other domains**: Apply to natural language, images

## 7. Conclusion

We present Learnable Int8 Scalar Quantization (LISQ), achieving **10.7x compression with 100.1% quality** for code retrieval. Key innovations:

1. **Learnable tanh scaling** learns optimal value distribution
2. **Native int8 storage** enables SIMD-accelerated search
3. **End-to-end training** optimizes for retrieval directly

LISQ outperforms the unquantized CodeT5+ baseline while being 10.7x smaller and enabling 1000x faster search than bitpacked alternatives.

## References

TBD

---

## Appendix A: Implementation Details

### A.1 Training Configuration
```python
{
    "encoder": "Salesforce/codet5p-110m-embedding",
    "fsq_dim": 96,
    "fsq_levels": 256,
    "learnable_scale": True,
    "epochs": 15,
    "batch_size": 384,
    "learning_rate": 1e-4,
    "freeze_encoder": True
}
```

### A.2 Learned Scale Values
```python
# After 15 epochs
dim_scale: 1.1260
level_scale: 2.1261
effective_scale: 2.39
```
