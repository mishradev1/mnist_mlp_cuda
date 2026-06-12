# MNIST MLP in C/CUDA

A simple, beginner-friendly Multi-Layer Perceptron (MLP) implemented from scratch
in C and CUDA to classify MNIST handwritten digits.

**Inspired by and borrows activation code from [llm.c](https://github.com/karpathy/llm.c) by Andrej Karpathy.**

---

## Architecture

```
Input (784)  →  Linear(784→256)  →  ReLU  →  Linear(256→128)  →  ReLU  →  Linear(128→64)  →  ReLU  →  Linear(64→10)  →  Softmax
```

4 linear layers (3 hidden + 1 output), trained with cross-entropy loss and SGD.

---

## Files

| File | Description |
|------|-------------|
| `mlp.cu` | Main CUDA source: all kernels, forward/backward, training loop |
| `mnist_loader.h` | Pure-C MNIST binary file reader |
| `Makefile` | Build instructions |
| `download_mnist.py` | Helper to download & save MNIST in binary format |

---

## Requirements

- CUDA Toolkit ≥ 11.0
- A CUDA-capable GPU
- Python 3 + `numpy` (only for downloading MNIST data)

---

## Quick Start

```bash
# 1. Download MNIST data
python download_mnist.py

# 2. Build
make

# 3. Train!
./mlp
```

---

## Key Concepts Implemented

- **Matrix Multiplication** kernel from scratch (each thread computes one output cell)
- **ReLU** activation (borrowed from llm.c pattern, simplified)
- **Softmax** + **Cross-Entropy Loss** (numerically stable, borrowed from llm.c)
- **Backpropagation** through each layer manually
- **SGD** optimizer with momentum
- Host↔Device memory transfers with `cudaMemcpy`
