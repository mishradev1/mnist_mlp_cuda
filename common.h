/*
 * common.h  -  Shared constants, macros, and CUDA error-checking helper.
 *
 * Include this in every translation unit that needs the network dimensions,
 * training hyper-parameters, or the cudaCheck / CEIL_DIV utilities.
 */

#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// ============================================================================
// Network dimensions
// ============================================================================
#define INPUT_SIZE   784    // 28*28 pixels
#define HIDDEN1_SIZE 256    // 1st hidden layer neurons
#define HIDDEN2_SIZE 128    // 2nd hidden layer neurons
#define HIDDEN3_SIZE 64     // 3rd hidden layer neurons
#define OUTPUT_SIZE  10     // 10 digit classes (0-9)

// ============================================================================
// Training hyper-parameters
// ============================================================================
#define BATCH_SIZE    128    // number of samples per gradient update
#define LEARNING_RATE 0.01f // how big each gradient step is
#define MOMENTUM      0.9f  // SGD momentum coefficient
#define NUM_EPOCHS    10    // how many times we pass through the full dataset

// ============================================================================
// Kernel launch helpers
// ============================================================================

// Block size for 1-D GPU kernels (must be a power of 2, <=1024)
#define BLOCK_SIZE 256

// Compute how many blocks we need to cover N elements.
// e.g. CEIL_DIV(1000, 256) = 4  (3 full blocks + 1 partial)
// Directly borrowed from llm.c's cuda_common.h
#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

// ============================================================================
// CUDA error checking
// ============================================================================

// Wrapper macro: if a CUDA call fails, print the error and quit.
// Pattern borrowed from llm.c's cuda_common.h
#define cudaCheck(err) do { \
    if ((err) != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d  %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

#endif // COMMON_H
