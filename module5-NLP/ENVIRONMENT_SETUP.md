# Module 5 NLP — Environment Setup Guide

**Date:** 2026-08-02  
**Python:** 3.13 (CPython 3.13.13)  
**Package manager:** [uv](https://github.com/astral-sh/uv)  
**Virtual environment:** `.venv/` (in project root)

---

## 1. Prerequisites

| Tool | Install command |
|---|---|
| `uv` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Python 3.13 | `uv python install 3.13` (uv manages it automatically) |
| NVIDIA driver | Required for GPU — verify with `nvidia-smi` |

> **GPU note:** `tensorflow[and-cuda]` and `sentence-transformers` (via torch) bundle their own CUDA libraries. You do **not** need a system CUDA toolkit for TensorFlow GPU. `llama-cpp-python` GPU support is the exception — see Section 5.

---

## 2. Quick Setup (Reproducible)

```bash
# Clone / navigate to the project
cd module5-NLP

# Create virtual environment with Python 3.13
uv venv --python 3.13

# Install all pinned dependencies
uv sync
```

That's it. `uv sync` reads `pyproject.toml` and `uv.lock` to reproduce the exact environment.

---

## 3. Full Dependency List

All versions below are exact pins resolved against Python 3.13.13 on Linux x86_64.

| Package | Version | Purpose |
|---|---|---|
| `chromadb` | 1.5.9 | Vector database for RAG |
| `gensim` | 4.4.0 | Word embeddings (Word2Vec, FastText) |
| `huggingface-hub` | 1.26.0 | Model/dataset downloads from HF Hub |
| `langchain` | 1.3.14 | LLM chaining framework |
| `langchain-community` | 0.4.2 | LangChain community integrations |
| `llama-cpp-python` | 0.3.34 | Local LLM inference (llama.cpp binding) |
| `matplotlib` | 3.11.1 | Plotting |
| `missingno` | 0.5.2 | Missing data visualisation |
| `nltk` | 3.10.1 | Classical NLP toolkit |
| `numpy` | 2.5.1 | Numerical computing |
| `pandas` | 3.0.5 | DataFrames |
| `pymupdf` | 1.28.0 | PDF parsing |
| `scikit-learn` | 1.9.0 | Machine learning |
| `seaborn` | 0.13.2 | Statistical visualisation |
| `sentence-transformers` | 5.6.1 | Sentence/text embeddings (uses torch) |
| `spacy` | 3.8.14 | Industrial NLP pipeline |
| `tensorflow[and-cuda]` | 2.21.0 | Deep learning (GPU via bundled CUDA) |
| `tiktoken` | 0.13.0 | OpenAI tokenizer |
| `unidecode` | 1.4.0 | Unicode to ASCII transliteration |
| `zeugma` | 0.49 | Text feature extraction |

---

## 4. GPU Configuration

### TensorFlow
`tensorflow[and-cuda]` bundles CUDA 12.x libraries internally — no `nvidia-cuda-toolkit` system install required. The NVIDIA **driver** must be present (`nvidia-smi` should show your GPU).

**Important — import order:** TensorFlow detects the GPU correctly when torch is already imported. In notebooks, put this at the top:

```python
import torch          # initialises NVIDIA driver context
import tensorflow as tf

print(tf.config.list_physical_devices('GPU'))  # should show your GPU
```

**First-run JIT warning:** TF 2.21.0 was not compiled with prebuilt CUDA kernels for compute capability 12.0a (modern GPUs). On first use, TF JIT-compiles kernels from PTX — this can take a few minutes but is a one-time cost.

### sentence-transformers / torch
GPU is available automatically via `torch.cuda.is_available()` — no extra steps.

---

## 5. llama-cpp-python — GPU Rebuild (Optional)

The installed `llama-cpp-python==0.3.34` is **CPU-only** by default. Reason: building with CUDA requires `nvcc` (the CUDA compiler toolkit), which is separate from the NVIDIA driver.

To enable GPU inference:

```bash
# Step 1 — install CUDA toolkit (provides nvcc)
sudo apt install nvidia-cuda-toolkit

# Step 2 — rebuild llama-cpp-python with CUDA backend
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install llama-cpp-python \
    --no-binary llama-cpp-python \
    --reinstall
```

Verify after rebuild:

```python
from llama_cpp import Llama
model = Llama(model_path="your-model.gguf", n_gpu_layers=35)
```

---

## 6. Changes vs Original Package Specification

Some packages resolved to newer versions than the originally requested minimums, or were removed due to Python 3.13 incompatibility:

| Package | Requested | Resolved | Reason |
|---|---|---|---|
| `pandas` | `>=2.2.2` | `3.0.5` | 2.2.x has no cp313 wheel; 3.0.5 is the first compatible release |
| `numpy` | `>=2.3.3` | `2.5.1` | Latest compatible version |
| `huggingface-hub` | `>=0.35.3` | `1.26.0` | Latest |
| `langchain` | `>=0.3.27` | `1.3.14` | Latest |
| `langchain-community` | `>=0.3.31` | `0.4.2` | Latest |
| `chromadb` | `>=1.1.1` | `1.5.9` | Latest |
| `sentence-transformers` | `>=5.1.1` | `5.6.1` | Latest |
| `tiktoken` | `>=0.12.0` | `0.13.0` | Latest |
| `pymupdf` | `>=1.26.5` | `1.28.0` | Latest |
| `fasttext` | `==0.9.3` | **removed** | No Python 3.13 wheels; build fails |

---

## 7. Verify Your Installation

Run from the project root:

```bash
uv run python -c "
import os; os.chdir('/tmp')   # avoids nltk CWD security check
import torch, tensorflow as tf
import numpy, pandas, sklearn, seaborn, nltk, matplotlib
import gensim, zeugma, langchain, chromadb
import sentence_transformers, tiktoken, pymupdf, huggingface_hub
print('tensorflow:', tf.__version__)
print('numpy:', numpy.__version__)
print('pandas:', pandas.__version__)
print('GPU (TF):', bool(tf.config.list_physical_devices('GPU')))
print('GPU (torch):', torch.cuda.is_available())
print('ALL OK')
"
```

> **Note on the `os.chdir('/tmp')` line:** `nltk` performs a security check that blocks importing `regex` from the project's working directory. Changing directory before importing avoids this. This is only needed in scripts run from the project root — Jupyter notebooks are unaffected.
