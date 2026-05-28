# KEMHA V2: Knowledge-Enhanced Multi-modal Hybrid Architecture

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A multimodal fake news detection method based on news element modeling and evidence reasoning, featuring dual-pathway architecture and Mixture-of-Experts fusion.

## Architecture
![Framework Architecture](framework.png)
```

### Two Pathways

| Pathway | Description | Features |
|---------|------------|---------|
| **Coarse-grained** | Multi-modal embeddings | CLIP text/image + Emotion features |
| **Fine-grained** | LLM-based reasoning | BERT encoding + LLM-generated reasoning summary |

### Model Variants

| Model | Description |
|-------|-------------|
| `kemha` | Full KEMHA (Coarse + Fine + MoE) |
| `kemha_no_coarse` | Fine pathway only |
| `kemha_no_fine` | Coarse pathway only |
| `kemha_concat` | Simple concatenation instead of MoE |
| `kemha_softmax_moe` | Softmax-based MoE ablation |

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/KEMHA_V2.git
cd KEMHA_V2

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Data Preparation

This project requires extracted feature files. You need to download original datasets and run feature extraction yourself.


### Download Pre-trained Models

| Model | Description | Download Link |
|-------|-------------|--------------|
| **CLIP** | Vision-language model | [HuggingFace](https://huggingface.co/openai/clip-vit-base-patch32) |
| **BERT** | English language model | [HuggingFace](https://huggingface.co/bert-base-uncased) |
| **Chinese RoBERTa** | Chinese language model | [HuggingFace](https://huggingface.co/bert-base-chinese) |
| **DualEmotion** | Emotion feature extraction | [GitHub](https://github.com/ICTMCG/DualEmotion) |

### Emotion Resources

Follow instructions at [DualEmotion](https://github.com/ICTMCG/DualEmotion) to set up emotion lexicon resources.

### Expected Data Directory Structure

After preprocessing, your data directory should look like:

```
KEMHA_V2/
├── data/
│   ├── gossipcop/              # GossipCop dataset
│   │   ├── features/
│   │   │   ├── gossipcop_train_coarse.pt
│   │   │   ├── gossipcop_val_coarse.pt
│   │   │   ├── gossipcop_test_coarse.pt
│   │   │   ├── gossipcop_train_aux.pkl
│   │   │   ├── gossipcop_val_aux.pkl
│   │   │   └── gossipcop_test_aux.pkl
│   │   ├── train_reasoning_top10.csv
│   │   ├── val_reasoning_top10.csv
│   │   └── test_reasoning_top10.csv
│   │
│   └── weibo/                 # Weibo dataset
│       └── (similar structure)
```

### Setting API Keys (for Fine-grained Reasoning)

The fine-grained pathway requires LLM API keys. Set environment variables:

```bash
# Linux/Mac
export DASHSCOPE_API_KEY=your-aliyun-dashscope-key
export BOCHA_API_KEY=your-bocha-key

# Windows
set DASHSCOPE_API_KEY=your-aliyun-dashscope-key
set BOCHA_API_KEY=your-bocha-key
```

Alternatively, modify the default values in `models/fine-grained/README.md`.

### Using Custom Data Paths

Override default paths with environment variables:

```bash
# Linux/Mac
export KEMHA_DATA_ROOT=/path/to/your/data
export KEMHA_EMOTION_RESOURCES=/path/to/emotion/resources

# Windows
set KEMHA_DATA_ROOT=C:\path\to\data
set KEMHA_EMOTION_RESOURCES=C:\path\to\emotion\resources
```

## Quick Start

```bash
# Test the pipeline
python test_run.py

# Train with interactive selection
python train.py
```

## Usage

### Training

```bash
# Interactive mode (default)
python train.py

# Command line: GossipCop dataset (English)
python train.py gossipcop

# Command line: Weibo dataset (Chinese)
python train.py weibo
```

## Project Structure

```
KEMHA_V2/
├── config/                  # Configuration modules
│   ├── __init__.py
│   ���── base_config.py       # Base, GossipCop, Weibo configs
│
├── data/                   # Data loading
│   └── dataloaders/
│       └── base_dataloader.py
│
├── models/                # Neural network models
│   ├── fine-grained/      # LLM-based reasoning (requires API keys)
│   │   ├── encoder_fine_gs.py
│   │   ├── encoder_fine_wb_0326.py
│   │   └── README.md
│   ├── components/       # Core components (MoE, Alignment)
│   └── classifiers/     # Model architectures
│
├── trainers/            # Training logic
├── evaluators/          # Evaluation utilities
├── preprocessing/       # Feature extraction scripts
├── utils/               # Utility functions
│
├── train.py             # Training launcher
├── test_run.py         # Quick sanity check
└── README.md
```


## API Reference

```python
from config import get_config
from data.dataloaders import create_all_dataloaders
from models.classifiers import get_model
from trainers import training_loop
from evaluators import evaluate_model

# Setup
config = get_config('gossipcop')
model = get_model('kemha', config)

train_loader, val_loader, test_loader = create_all_dataloaders(config)

# Train
history = training_loop(model, train_loader, val_loader, config, save_dir='./checkpoints')

# Evaluate
metrics = evaluate_model(model, test_loader, config.device)
```


## Acknowledgments

- [CLIP](https://github.com/openai/CLIP) - OpenAI
- [BERT](https://huggingface.co/bert-base-uncased) - Hugging Face
- [BERT Chinese](https://huggingface.co/bert-base-chinese) - Hugging Face
- [DualEmotion](https://github.com/ICTMCG/DualEmotion) - ICTMCG
- [阿里云 DashScope](https://dashscope.console.aliyun.com/) - LLM API Service
- [Bocha](https://bocha.ai/) - Web Search
- [GossipCop (FakeNewsNet)](https://arxiv.org/abs/1809.01286) 
