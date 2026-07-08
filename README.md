# MNIST Digit Classification with a Vision Transformer

A compact, educational implementation of a **Vision Transformer (ViT)** for handwritten digit classification on the MNIST dataset. Built from scratch in PyTorch with clearly separated components — patch embedding, transformer encoder blocks, and a classification head — so each stage of the pipeline is easy to follow.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white" alt="Python 3.13"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Dataset-MNIST-green" alt="MNIST"/>
  <img src="https://img.shields.io/badge/Test%20Accuracy-97.94%25-brightgreen" alt="Test Accuracy"/>
</p>

---

## Overview

This project demonstrates how a transformer can classify images without convolutions in the main backbone. Each 28×28 MNIST image is split into **4×4 patches**, embedded into a sequence of tokens, processed by a stack of **self-attention blocks**, and classified using **global average pooling** over patch tokens.

The implementation prioritizes clarity over scale: a lightweight ViT that trains in roughly an hour on CPU and reaches **~98% test accuracy** in 10 epochs.

---

## Key Features

- **From-scratch ViT components** — `PatchEmbedding`, `TransformerBlock`, and `VisionTransformer` defined explicitly in a single script
- **Pre-LayerNorm architecture** — standard transformer design with residual connections and GELU activations
- **Global Average Pooling (GAP)** — no `[CLS]` token; patch representations are averaged before classification
- **Automatic dataset download** — MNIST is fetched and cached under `./data` on first run
- **Training visualization** — loss and accuracy curves saved to `training_curves.png`

---

## Architecture

```mermaid
flowchart LR
    A["Input Image<br/>28 × 28 × 1"] --> B["Patch Embedding<br/>4 × 4 conv, stride 4"]
    B --> C["49 Patch Tokens<br/>embed_dim = 64"]
    C --> D["+ Positional<br/>Embeddings"]
    D --> E["Transformer Encoder<br/>4 × blocks"]
    E --> F["Layer Norm"]
    F --> G["Global Average Pooling"]
    G --> H["Linear Head<br/>10 classes"]
```

Each **Transformer block** applies:

1. Layer Norm → Multi-Head Self-Attention → Residual
2. Layer Norm → Feed-Forward Network (GELU) → Residual

---

## Results

Representative run on **CPU** with default hyperparameters (10 epochs):

| Epoch | Train Loss | Test Accuracy |
|:-----:|:----------:|:-------------:|
| 1     | 0.6190     | 94.58%        |
| 3     | 0.1138     | 97.19%        |
| 6     | 0.0644     | 97.60%        |
| 10    | **0.0404** | **97.94%**    |

After training, open `training_curves.png` for a side-by-side view of loss and accuracy over epochs.

---

## Project Structure

```
MNIST-Digit-Classification-with-a-Vision-Transformer/
├── main.py                 # Model definition, training loop, and plotting
├── requirements.txt        # Python dependencies
├── README.md
├── data/                   # MNIST dataset (auto-downloaded)
├── training_curves.png     # Generated after training
└── venv/                   # Local virtual environment (optional)
```

---

## Getting Started

### Prerequisites

- **Python 3.13** (recommended — `matplotlib` is not yet available on Python 3.14)
- `pip` (bundled with Python)
- ~2 GB free disk space for dependencies and MNIST data

> **GPU optional.** The script automatically uses CUDA when available; otherwise it falls back to CPU.

### 1. Clone the repository

```bash
git clone https://github.com/subhan-liaqat/MNIST-Digit-Classification-with-a-Vision-Transformer.git
cd MNIST-Digit-Classification-with-a-Vision-Transformer
```

### 2. Create a virtual environment

**Windows (PowerShell)**

```powershell
py -3.13 -m venv venv
```

**Windows (Git Bash) / macOS / Linux**

```bash
python3.13 -m venv venv
```

### 3. Install dependencies

PyTorch must be installed from its own index. Install it first, then the remaining packages from PyPI.

**Windows (PowerShell)**

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install tqdm matplotlib
```

**Git Bash / macOS / Linux**

```bash
source venv/Scripts/activate   # use venv/bin/activate on macOS/Linux
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install tqdm matplotlib
```

> For **GPU** support, replace the PyTorch index URL with the appropriate wheel from [pytorch.org](https://pytorch.org/get-started/locally/).

### 4. Run training

**PowerShell**

```powershell
.\venv\Scripts\python.exe main.py
```

**Git Bash**

```bash
source venv/Scripts/activate
python main.py
```

You should see per-epoch progress bars, loss values, and test accuracy printed to the terminal. Training on CPU typically takes **60–70 minutes** for 10 epochs.

---

## Hyperparameters

All settings are defined at the top of `main.py` and can be tuned without changing model code:

| Parameter       | Value   | Description                              |
|-----------------|---------|------------------------------------------|
| `BATCH_SIZE`    | 64      | Mini-batch size                          |
| `EPOCHS`        | 10      | Number of training passes over the dataset |
| `LEARNING_RATE` | 1e-3    | AdamW learning rate                      |
| `IMG_SIZE`      | 28      | MNIST image resolution                   |
| `PATCH_SIZE`    | 4       | Patch size → 7×7 grid = 49 tokens      |
| `EMBED_DIM`     | 64      | Token embedding dimension                |
| `NUM_HEADS`     | 4       | Attention heads per block                |
| `MLP_RATIO`     | 4.0     | FFN hidden dim = `EMBED_DIM × MLP_RATIO` |
| `DEPTH`         | 4       | Number of transformer encoder blocks     |
| `NUM_CLASSES`   | 10      | Digit classes (0–9)                      |

For quick smoke tests, try `EPOCHS = 2` before a full run.

---

## Model Pipeline (Tensor Shapes)

| Stage                  | Shape              |
|------------------------|--------------------|
| Input batch            | `[B, 1, 28, 28]`   |
| After patch embedding  | `[B, 49, 64]`      |
| After transformer stack| `[B, 49, 64]`      |
| After global avg pool  | `[B, 64]`          |
| Output logits          | `[B, 10]`          |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `python` or `pip` not found | On Windows, use `py -3.13` or call `venv\Scripts\python.exe` directly |
| `matplotlib` install fails | Use Python **3.13**, not 3.14 |
| Venv activation fails in Git Bash | Use `source venv/Scripts/activate` (forward slashes) |
| Plot window does not appear | Check `training_curves.png` — it is always saved to disk |

---

## References

- Dosovitskiy, A. et al. [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*](https://arxiv.org/abs/2010.11929) (ICLR 2021)
- [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

---

## License

This project is provided for educational purposes. Feel free to use and modify it for learning, research, or portfolio work.
