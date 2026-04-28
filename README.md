# LLM Optimization Research

Post-training compression experiments on **LiquidAI/LFM2.5-1.2B-Instruct** covering
pruning, orthogonal rotation, quantization, and knowledge distillation.

---

## Setup

```bash
pip install -r requirements.txt
```

The notebooks run on Kaggle (two A100s) and use `kaggle_secrets` to fetch the
Hugging Face token. If you run them locally, replace the secrets block with:

```python
HF_TOKEN = "your_token_here"
```

---

## Repository layout

```
.
├── utils.py          # Shared: evaluation (PPL, KL), activation stats, size reporting
├── rotation.py       # Hadamard, block-diagonal, pairwise rotation + RotatedFFN
├── pruning.py        # Random, magnitude, and structured neuron pruning
├── quantization.py   # int8 (torchao) and int4 NF4 (bitsandbytes) helpers
│
├── 01_pruning.ipynb               
├── 02_rotation_quantization.ipynb
├── 03_distillation.ipynb
│
├── requirements.txt

```

---

## Notebooks

| Notebook | What it does |
|---|---|
| `01_pruning.ipynb` | Random masking, magnitude pruning, structured neuron pruning across 5 sparsity levels. Restores weights between runs. |
| `02_rotation_quantization.ipynb` | Applies three rotation strategies (full Hadamard, block-diagonal, pairwise butterfly) before int4 NF4 quantization. Reports PPL, KL divergence, and model size with overhead breakdown. |
| `03_distillation.ipynb` | Trains LoRA adapters on the quantized model using teacher logits as the distillation signal. Compares PPL and KL before and after. |
