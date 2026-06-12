# Makefile for mnist_mlp_cuda
#
# Requirements:
#   - NVIDIA CUDA Toolkit installed (nvcc must be in PATH)
#   - A CUDA-capable GPU
#
# Usage:
#   make        - build the binary
#   make clean  - remove build artifacts
#   make run    - build and run
#
# Source layout:
#   common.h        - shared constants and CUDA error-checking macro
#   kernels.cuh     - CUDA kernel declarations
#   mlp.h / mlp.cu  - MLP struct + forward/backward/update/evaluate API
#   main.cu         - entry point (data loading + training loop)
#   mnist_loader.h  - MNIST IDX file loader

# Compiler
NVCC = nvcc

# Output binary name
TARGET = mlp

# Source files (order matters: mlp.cu must come before main.cu so nvcc
# sees the kernel definitions before the translation unit that calls them)
SRCS = mlp.cu main.cu

# Headers (used as dependencies so make rebuilds on any header change)
HDRS = common.h kernels.cuh mlp.h mnist_loader.h

# Compilation flags:
#   -O2          : optimization level 2 (faster but still debuggable)
#   -arch        : GPU architecture. Common values:
#                    sm_75  for Turing  (RTX 20xx, T4)   <-- Google Colab T4 default
#                    sm_80  for Ampere  (A100)
#                    sm_86  for Ampere  (RTX 30xx)
#                    sm_89  for Ada     (RTX 40xx)
#                    sm_70  for Volta   (V100)
#                  Override from the command line: make ARCH=sm_86
#   -lm          : link math library (for sqrtf, logf etc.)
ARCH      ?= sm_75
NVCCFLAGS = -O2 -arch=$(ARCH) -lm

# Default target
all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) -o $(TARGET) $(SRCS)
	@echo ""
	@echo "Build successful! Run with: ./$(TARGET)"

run: all
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
