# LLM Inference Optimization via Pruning and Quantization
### Model: LiquidAI/LFM2.5-1.2B-Instruct

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Experimental Setup](#2-experimental-setup)
3. [Track 1 — Pruning & Sparsification](#3-track-1--pruning--sparsification)
   - 3.1 [Random Masking](#31-random-masking)
   - 3.2 [Magnitude Pruning (Unstructured)](#32-magnitude-pruning-unstructured)
   - 3.3 [Structured Pruning by L2 Norm](#33-structured-pruning-by-l2-norm)
   - 3.4 [Selective Structured Pruning by Activation Score](#34-selective-structured-pruning-by-activation-score)
4. [Track 2 — Rotation + Quantization](#4-track-2--rotation--quantization)
   - 4.1 [Why Rotation Helps Quantization](#41-why-rotation-helps-quantization)
   - 4.2 [Results](#42-results)
   - 4.3 [Analysis per Method](#43-analysis-per-method)
5. [Track 3 — Recovery via LoRA + Distillation](#5-track-3--recovery-via-lora--distillation)
   - 5.1 [Setup](#51-setup)
   - 5.2 [Results](#52-results)
   - 5.3 [Analysis](#53-analysis)
6. [Overall Conclusions](#6-overall-conclusions)

---

## 1. Problem Statement

**Goal:** reduce model size and inference cost without significant degradation in generation quality, or with the ability to partially recover lost quality through additional methods.


The research was split into three tracks run sequentially:

1. Pruning / sparsity
2. Rotation + quantization
3. Recovery

---

## 2. Experimental Setup

### Model

**LiquidAI/LFM2.5-1.2B-Instruct** — a 1.2B Liquid Foundation Model.

| Parameter | Value |
|---|---|
| Layers (L) | 16 |
| Hidden dimension (d) | 2048 |
| FFN dimension (f) | 12 288 |
| Attention heads (hq) | 32 |
| KV heads (hkv) | 8 |
| Vocabulary size | 65 536 |
| Max context length | 128 000 |
| Total parameters | 1 170 340 608 |

### Dataset

WikiText-2 (`wikitext-2-raw-v1`).

### Metrics

Two metrics were tracked throughout all experiments:

- **KL divergence** *(primary)*.
- **Perplexity (PPL)** *(secondary)*.
Baseline perplexity: **32.36**.

### Additional Libraries

| Purpose | Library |
|---|---|
| 4-bit quantization | `bitsandbytes` |
| LoRA adapters | `peft` |
| Distillation training | `trl` |

---

## 3. Track 1 — Pruning & Sparsification

Four approaches were tested in increasing order of sophistication.

### 3.1 Random Masking

Weights in all FFN layers were zeroed out uniformly at random according to a sparsity ratio.

| Sparsity | PPL | KL |
|---|---|---|
| Baseline | 32.36 | — |
| 0.1 | 487.25 | 3.32 |
| 0.2 | 2 362.07 | 5.00 |
| 0.3 | 16 570.79 | 7.12 |
| 0.4 | 532 740.69 | 10.63 |
| 0.5 | 37 425 340 | 15.07 |

**Why it fails.** Transformer weights are not uniformly important. Each weight participates in a precise linear combination that encodes learned features. Random zeroing destroys these combinations indiscriminately — even a 10% random mask hits critical weights with high probability, causing cascading errors through all 16 layers.

Adding Hadamard rotation before random masking did not help — the rotation spreads information more evenly, but the mask is still blind to importance.

Semi-structured 2:4 random masks were also tested and proved equally destructive in this setting.

---

### 3.2 Magnitude Pruning (Unstructured)

The smallest-magnitude weights across all FFN layers were zeroed out using a global threshold.

| Sparsity | PPL | KL |
|---|---|---|
| Baseline | 32.36 | — |
| 0.1 | 33.62 | 0.01 |
| 0.2 | 34.08 | 0.07 |
| 0.3 | 35.13 | 0.22 |
| 0.4 | 43.26 | 0.51 |
| 0.5 | 59.73 | 0.98 |

**Why it works better.** Small-magnitude weights contribute little to any particular activation — they are already close to noise. Removing them causes much smaller perturbations than random removal.

However, unstructured sparsity produces irregular zero patterns. Standard dense hardware cannot skip these zeros during matrix multiplication without a sparse format conversion, which adds memory overhead and indexing latency.

---

### 3.3 Structured Pruning by L2 Norm

Rather than zeroing individual weights, entire intermediate neurons were removed. Importance was estimated as the combined L2 norm of each neuron's row in `w1` and `w3` (the gate and up-projection matrices). The lowest-scoring neurons were zeroed across `w1`, `w3` (rows) and `w2` (corresponding columns).

| Sparsity | PPL | KL |
|---|---|---|
| Baseline | 32.36 | — |
| 0.1 | 84.21 | 1.40 |
| 0.2 | 132.12 | 1.90 |
| 0.3 | 213.17 | 2.44 |
| 0.4 | 335.10 | 2.94 |
| 0.5 | 590.09 | 3.55 |

**Why it underperforms unstructured magnitude pruning.** The L2 norm of a weight row captures how large the weights are, but says nothing about how often those neurons activate on real data. A neuron with large weights might rarely fire, while a neuron with smaller weights might be activated on almost every token. Applying the same sparsity ratio uniformly to all 16 layers is also aggressive: some layers are far more sensitive to pruning than others.

---

### 3.4 Selective Structured Pruning by Activation Score

To fix the two problems above (ignoring activations, ignoring per-layer sensitivity), a refined approach was implemented.

**Score formula** for each intermediate neuron `i` in each layer:

$$\text{score}_i = \overline{u}_i \cdot \|w_2[:, i]\|_2$$

Where:
- $\overline{u}_i$ — mean absolute activation of neuron `i` measured on the calibration set, where $u = \mathrm{silu}(w_1(x)) \cdot w_3(x)$
- $\|w_2[:, i]\|_2$ — L2 norm of the corresponding column of the down-projection matrix (output contribution)

A neuron scores high only if it is **both** frequently activated **and** has a large output footprint. Neurons that score low on either dimension are dispensable.

Layers were then ranked by their overall sensitivity to pruning, and pruning was applied **only to the least sensitive layers**, leaving the most critical layers untouched.

**Results (uniform activation-aware score across all layers):**

| Sparsity | PPL | KL |
|---|---|---|
| Baseline | 32.36 | — |
| 0.1 | 35.53 | 0.169 |
| 0.2 | 41.25 | 0.381 |
| 0.3 | 51.10 | 0.627 |
| 0.4 | 67.97 | 0.958 |
| 0.5 | 98.22 | 1.377 |

**Results (layer-selective: pruning applied only to N least sensitive layers):**

| Applied to | Sparsity per selected layer | KL |
|---|---|---|
| Top-6 least sensitive layers | 5% | **0.0233** |
| Top-10 layers | 5% | 0.0446 |
| Top-12 layers | 5% | 0.0572 |
| Top-4 layers | 10% | **0.0312** |
| Top-6 layers | 10% | 0.0486 |
| Top-8 layers | 10% | 0.0678 |

**Why it works.** The score correctly identifies neurons that can be removed: zero expected contribution to output. Restricting pruning to the least sensitive layers avoids touching the bottleneck layers that disproportionately affect the output distribution.

**Memory savings** with pruning 10% on top-8 layers:

Neurons removed per layer:

12,288 × 0.10 = 1,228 neurons

Params saved per pruned neuron (SwiGLU has three matrices touching each intermediate neuron):

| Matrix | Shape |	Params removed per neuron |
|---|---|---|
| w1 (gate proj) |	[f, d]	| 1 row → 2,048 |
| w3 (up proj)	| [f, d]	| 1 row → 2,048 |
| w2 (down proj)	| [d, f]	| 1 column → 2,048 |
| Total	| |	6,144|

Per layer:

1,228 × 6,144 = 7,544,832 params

Across 8 layers:

8 × 7,544,832 = 60,358,656 params

Memory savings in bfloat16:

60,358,656 × 2 bytes = 120,717,312 bytes ≈ 115.1 MB



**Summary of pruning findings.** The only practically useful form of pruning found was **activation-aware selective structured pruning**. It achieves KL < 0.07 at moderate sparsity on the safest layers — a meaningful compression with acceptable quality loss and hardware-friendly zero patterns.

---

## 4. Track 2 — Rotation + Quantization

### 4.1 Why Rotation Helps Quantization

Post-training quantization to INT4 introduces quantization error that scales with the **range** of values being quantized per group. If a weight matrix has a few very large values (outliers), the quantization grid must accommodate them — which means all other values get coarser resolution.

An orthogonal rotation `R` applied to the weight matrix before quantization preserves the mathematical equivalence of the model (`W → W @ R`, `x → R^T @ x`) but **redistributes magnitude across dimensions**. After rotation, extreme outliers are spread across many dimensions rather than concentrated in a few, reducing the worst-case quantization range and thereby reducing average quantization error.

Three rotation strategies were compared, representing different points on the complexity–coverage tradeoff:

| Rotation | How it mixes dimensions | Storage |
|---|---|---|
| **Full Hadamard** | All d dimensions together | d² × 2 bytes |
| **Block-diagonal** | Groups of k dimensions (k=64) | (d/k) × k² × 2 bytes |
| **Pairwise butterfly** | Adjacent pairs, two passes | d² × 2 bytes (but 4 non-zeros/row) |

### 4.2 Results

| Method | PPL | KL | Total MB | Overhead MB | Compression |
|---|---|---|---|---|---|
| Baseline (bf16) | 32.36 | 0.000000 | 2 232.2 | 0.00 | 1.00× |
| Plain INT4 | 40.67 | 0.285424 | 385.9 | 42.88 | 5.78× |
| Full Hadamard + INT4 | 36.22 | 0.250038 | 393.9 | 50.88 | 5.67× |
| Block-diagonal + INT4 | **35.09** | **0.247636** | 522.6 | 179.53 | 4.27× |
| Pairwise butterfly + INT4 | 35.70 | 0.248130 | 393.9 | 50.88 | 5.67× |
| Plain INT8 | 31.89 | 0.002898 | 1 263.6 | 19.44 | 1.77× |

### 4.3 Analysis per Method

**Plain INT4 without rotation** is the weakest 4-bit result (KL 0.285, PPL 40.67). The raw weight matrices of this model have enough outlier structure to cause notable quantization error.

**Full Hadamard + INT4** reduces KL from 0.285 to 0.250 — a meaningful improvement. The full Hadamard matrix provides the strongest possible mixing (every output dimension is a function of every input dimension), which fully eliminates structured outliers. However, the improvement is moderate because the full Hadamard bakes d=2048 dimensions together, which is theoretically optimal but not necessarily the most efficient use of the rotation budget.

**Block-diagonal + INT4** achieves the **best result** (KL 0.248, PPL 35.09). Each 64-dimensional Hadamard block redistributes outliers locally. Even 16-dimensional Hadamard block led to comparable result.


> **Note on the overhead figure.** The block-diagonal overhead (179.53 MB) in the table appears larger than the full Hadamard overhead (50.88 MB). This is an artifact of the dense-matrix implementation: both matrices are materialized in full as d×d tensors. In a proper sparse implementation, the block-diagonal matrix stores only d/k independent k×k blocks — a storage cost of `(d/k) × k²` values instead of `d²`. At d=2048, k=64, this is 64× smaller than the full Hadamard. Additionally, the block structure reduces the rotation's computational complexity from O(d²) to O(d log d) during inference pre-processing.

**Pairwise butterfly + INT4** scores between full Hadamard and block-diagonal (KL 0.248, PPL 35.70). The two-pass butterfly crosses block boundaries — something block-diagonal cannot do — but the improvement over block-diagonal is negligible while the storage overhead matches the full Hadamard.

**Plain INT8** is nearly lossless (KL 0.003, PPL 31.89) but only achieves 1.77× compression — far below the ~5.7× of the rotation+INT4 approaches.

---

## 5. Track 3 — Recovery via LoRA + Distillation

### 5.1 Setup

Despite rotation improving INT4 quantization noticeably, the compressed model still had a KL ≈ 0.243 against the original — a gap worth attempting to close.


**Architecture:**

| Role | Model |
|---|---|
| Teacher | Original fp16 model |
| Student | Hadamard + INT4 NF4 quantized model |

**LoRA configuration:**

```
target_modules = "all-linear"
r = 32
lora_dropout = 0.05
use_rslora = True
bias = "none"
```

| | Value |
|---|---|
| Trainable parameters | 22 216 704 |
| Total parameters | 1 326 775 040 |
| Trainable share | 1.67% |

**Training setup:**

| Hyperparameter | Value |
|---|---|
| Training examples | 4 530 (filtered WikiText-2 train split) |
| Steps | 2 000 |
| Gradient accumulation | 4 steps |
| Optimizer | Adam |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| LR schedule | CosineAnnealingLR |

**Loss function:** temperature-scaled KL divergence between teacher and student logits, computed in float32 (lower precision caused numerical instabilities during training).

### 5.2 Results

| Model | PPL | KL |
|---|---|---|
| Teacher (fp16) | 32.36 | — |
| Student before LoRA (Hadamard + INT4) | 37.36 | 0.2437 |
| Student after LoRA + distillation | **35.19** | **0.2138** |


The recovery is real — PPL dropped by 2.17 and KL by 0.030. The student learned to partially imitate the teacher's distribution without forgetting the quantized weights. 

**Why the recovery is partial.** Several compounding factors limit what 1.67% of trainable LoRA parameters can fix:

1. **Limited data and steps.** 4 530 examples from a single domain (Wikipedia) and 2 000 training steps is a modest calibration. The teacher's logit distribution is rich across all domains; the student only trains to match it on this slice.

2. **LoRA rank constraint.** Rank 32 adapters can represent a limited subspace of corrections. The full correction between a quantized model and its fp16 counterpart may require higher-rank approximations.

**What to try next.** A more ambitious recovery experiment would use: a larger and more diverse calibration dataset, higher LoRA rank (64–128), more training steps with careful cosine warmup, and potentially layer-wise learning rates (lower rates for early layers, which are more sensitive).

---

## 6. Overall Conclusions

| Approach | Best result | Practical viability |
|---|---|---|
| Random masking | KL > 3 at 10% sparsity | Not viable |
| Magnitude pruning (unstructured) | KL ≈ 0.01 at 10% sparsity | Good quality, but irregular sparsity is hard to accelerate |
| Structured pruning (L2 norm) | KL ≈ 1.4 at 10% sparsity | Too aggressive |
| **Selective structured pruning** | **KL ≈ 0.023 at 5% on safe layers** | Hardware-friendly, quality preserved |
| Plain INT4 | KL = 0.285, **5.78× compression** | Large quality gap |
| **Block-diagonal + INT4** | **KL = 0.248, 4.27× compression** | Best quality/compression among 4-bit |
| Full Hadamard + INT4 | KL = 0.250, 5.67× compression | Slightly worse quality, smaller overhead |
| Pairwise butterfly + INT4 | KL = 0.248, 5.67× compression | No benefit over block-diagonal |
| **LoRA + distillation recovery** | **KL: 0.244 → 0.214** | Meaningful but partial recovery |

**Three takeaways:**

1. **Rotation before INT4 quantization is worth the cost.** Even the cheapest rotation (block-diagonal) reduces KL by ~13% relative to plain INT4 while maintaining strong compression. The overhead is small and can be made negligible with a sparse block-diagonal implementation.

2. **Weight magnitude alone is a poor pruning criterion.** A neuron's importance is determined by how much it activates on real data multiplied by how much that activation affects the output.

3. **LoRA recovery after quantization works but has a ceiling.** The ceiling is set by the degree of information loss in the quantization step and the capacity of the low-rank adapter.
