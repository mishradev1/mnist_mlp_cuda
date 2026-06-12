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

# Compiler
NVCC = nvcc

# Output binary name
TARGET = mlp

# Source file
SRC = mlp.cu

# Compilation flags:
#   -O2          : optimization level 2 (faster but still debuggable)
#   -arch=sm_86  : target Ampere GPUs (RTX 30xx). Change to:
#                    sm_75 for Turing (RTX 20xx, T4)
#                    sm_80 for A100
#                    sm_89 for Ada (RTX 40xx)
#                    sm_70 for Volta (V100)
#                  Or use -arch=native to auto-detect your GPU
#   -lm          : link math library (for sqrtf, logf etc.)
NVCCFLAGS = -O2 -arch=sm_86 -lm

# Default target
all: $(TARGET)

$(TARGET): $(SRC) mnist_loader.h
	$(NVCC) $(NVCCFLAGS) -o $(TARGET) $(SRC)
	@echo ""
	@echo "Build successful! Run with: ./$(TARGET)"

run: all
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
