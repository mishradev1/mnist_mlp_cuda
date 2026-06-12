/*
 * mlp.cu  -  CUDA kernel implementations + MLP high-level operations.
 *
 * This file contains:
 *   1. All __global__ kernel bodies (matmul, relu, softmax, cross-entropy,
 *      backward kernels, SGD update).
 *   2. xavier_init() CPU helper.
 *   3. mlp_alloc / mlp_free / mlp_forward / mlp_backward /
 *      mlp_update / mlp_evaluate  -  the public MLP API used by main.cu.
 *
 * HOW THE KERNELS WORK (quick reference for beginners):
 *   - "__global__" : runs on GPU, called from CPU
 *   - "__device__" : runs on GPU, called from GPU only
 *   - blockIdx / threadIdx : built-in variables telling a thread "who am I?"
 *   - cudaMalloc  : allocates memory on GPU (like malloc but on GPU)
 *   - cudaMemcpy  : copies data between CPU and GPU
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "common.h"
#include "kernels.cuh"
#include "mlp.h"

// ============================================================================
// SECTION 1 — CUDA KERNEL IMPLEMENTATIONS
// ============================================================================

// ----------------------------------------------------------------------------
// 3a. Kernel: Matrix Multiply Forward Pass
//
// Computes:  out = inp * W^T + b
//   - inp  shape: [B x in_f]
//   - W    shape: [out_f x in_f]
//   - out  shape: [B x out_f]
//
// Each thread computes one output element out[row][col].
// ----------------------------------------------------------------------------
__global__ void matmul_forward(
    const float* inp,
    const float* W,
    const float* b,
    float*       out,
    int B, int in_f, int out_f
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // sample index
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // output neuron

    if (row >= B || col >= out_f) return;

    float sum = 0.0f;
    for (int k = 0; k < in_f; k++) {
        sum += inp[row * in_f + k] * W[col * in_f + k];
    }
    out[row * out_f + col] = sum + b[col];
}

// ----------------------------------------------------------------------------
// 3b. Kernel: ReLU Forward  (element-wise in-place)
// ----------------------------------------------------------------------------
__global__ void relu_forward(float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        x[idx] = (x[idx] > 0.0f) ? x[idx] : 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 3c. Kernel: ReLU Backward
//
// d_inp[i] = d_out[i]  if pre_relu[i] > 0   (gate open)
//            0          otherwise              (gate closed)
// ----------------------------------------------------------------------------
__global__ void relu_backward(
    float*       d_inp,
    const float* d_out,
    const float* pre_relu,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        d_inp[idx] = (pre_relu[idx] > 0.0f) ? d_out[idx] : 0.0f;
    }
}

// ----------------------------------------------------------------------------
// 3d. Kernel: Softmax Forward (numerically stable)
//
// Softmax(x_i) = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))
//
// Subtracting max(x) before exp() prevents overflow (exp(1000) = inf).
// Each CUDA block handles one sample (one row of the logits matrix).
// Stability trick borrowed from llm.c's fused_classifier.cuh.
// ----------------------------------------------------------------------------
__global__ void softmax_forward(
    float*       probs,
    const float* logits,
    int B, int C
) {
    int sample = blockIdx.x;
    if (sample >= B) return;

    const float* logit_row = logits + sample * C;
    float*       prob_row  = probs  + sample * C;

    // Step 1: Find maximum logit (for numerical stability)
    float max_val = -1e30f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        if (logit_row[i] > max_val) max_val = logit_row[i];
    }
    __shared__ float shared_max;
    if (threadIdx.x == 0) shared_max = -1e30f;
    __syncthreads();
    atomicMax((int*)&shared_max, __float_as_int(max_val));
    __syncthreads();
    max_val = shared_max;

    // Step 2: Compute exp(logit - max) and sum
    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = 0.0f;
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float e = expf(logit_row[i] - max_val);
        prob_row[i] = e;
        local_sum += e;
    }
    atomicAdd(&shared_sum, local_sum);
    __syncthreads();

    // Step 3: Normalize
    float inv_sum = 1.0f / shared_sum;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        prob_row[i] *= inv_sum;
    }
}

// ----------------------------------------------------------------------------
// 3e. Kernel: Cross-Entropy Loss + Gradient of Logits
//
// Loss:     L = -log( probs[label] )
// Gradient: d_logits[i] = (probs[i] - indicator(i == label)) / B
//
// The elegance here is that softmax + cross-entropy gradient simplifies to
// just (prob - 1_hot), which means we never need to differentiate softmax
// separately. Pattern inspired by llm.c's fused_classifier.cuh.
// ----------------------------------------------------------------------------
__global__ void cross_entropy_loss_and_grad(
    const float* probs,
    const int*   labels,
    float*       losses,
    float*       d_logits,
    int B, int C
) {
    int sample = blockIdx.x;
    if (sample >= B) return;

    const float* prob_row    = probs    + sample * C;
    float*       d_logit_row = d_logits + sample * C;
    int          label       = labels[sample];

    if (threadIdx.x == 0) {
        losses[sample] = -logf(prob_row[label] + 1e-7f);
    }

    float scale = 1.0f / (float)B;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float indicator = (i == label) ? 1.0f : 0.0f;
        d_logit_row[i] = (prob_row[i] - indicator) * scale;
    }
}

// ----------------------------------------------------------------------------
// 3f-i. Kernel: Gradient w.r.t. Weights
//
// dW[col, k] = sum_row( d_out[row, col] * inp[row, k] )
// ----------------------------------------------------------------------------
__global__ void matmul_backward_weight(
    float*       dW,
    const float* d_out,
    const float* inp,
    int B, int in_f, int out_f
) {
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    int k   = blockIdx.x * blockDim.x + threadIdx.x;

    if (col >= out_f || k >= in_f) return;

    float grad = 0.0f;
    for (int row = 0; row < B; row++) {
        grad += d_out[row * out_f + col] * inp[row * in_f + k];
    }
    dW[col * in_f + k] = grad;
}

// ----------------------------------------------------------------------------
// 3f-ii. Kernel: Gradient w.r.t. Biases
//
// db[col] = sum_row( d_out[row, col] )
// ----------------------------------------------------------------------------
__global__ void matmul_backward_bias(
    float*       db,
    const float* d_out,
    int B, int out_f
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= out_f) return;

    float grad = 0.0f;
    for (int row = 0; row < B; row++) {
        grad += d_out[row * out_f + col];
    }
    db[col] = grad;
}

// ----------------------------------------------------------------------------
// 3f-iii. Kernel: Gradient w.r.t. Inputs
//
// d_inp[row, k] = sum_col( d_out[row, col] * W[col, k] )
// ----------------------------------------------------------------------------
__global__ void matmul_backward_input(
    float*       d_inp,
    const float* d_out,
    const float* W,
    int B, int in_f, int out_f
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int k   = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= B || k >= in_f) return;

    float grad = 0.0f;
    for (int col = 0; col < out_f; col++) {
        grad += d_out[row * out_f + col] * W[col * in_f + k];
    }
    d_inp[row * in_f + k] = grad;
}

// ----------------------------------------------------------------------------
// 3g. Kernel: SGD Update with Momentum
//
// velocity = momentum * velocity - lr * grad
// param    = param + velocity
// ----------------------------------------------------------------------------
__global__ void sgd_update(
    float*       param,
    float*       velocity,
    const float* grad,
    float lr, float momentum, int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    velocity[idx] = momentum * velocity[idx] - lr * grad[idx];
    param[idx]   += velocity[idx];
}

// ============================================================================
// SECTION 2 — CPU HELPERS
// ============================================================================

// ----------------------------------------------------------------------------
// 4. Xavier/Glorot uniform weight initialization
//
// W ~ Uniform(-limit, +limit)  where  limit = sqrt(6 / (fan_in + fan_out))
//
// Keeps the variance of activations roughly equal across layers, preventing
// vanishing or exploding gradients at the start of training.
// ----------------------------------------------------------------------------
void xavier_init(float* W, int fan_in, int fan_out) {
    float limit = sqrtf(6.0f / (float)(fan_in + fan_out));
    for (int i = 0; i < fan_in * fan_out; i++) {
        W[i] = ((float)rand() / (float)RAND_MAX) * 2.0f * limit - limit;
    }
}

// ============================================================================
// SECTION 3 — MLP HIGH-LEVEL API IMPLEMENTATIONS
// ============================================================================

// Internal helper: 16x16 block (256 threads) for 2-D matmul-style kernels.
static const dim3 k_block2d(16, 16);

// Compute a 2-D grid that covers a (rows x cols) output matrix.
static inline dim3 make_grid2d(int rows, int cols) {
    return dim3(CEIL_DIV(cols, 16), CEIL_DIV(rows, 16));
}

// ----------------------------------------------------------------------------
// mlp_alloc  -  allocate + initialize all buffers
// ----------------------------------------------------------------------------
MLP* mlp_alloc(int batch_size) {
    MLP* net = (MLP*)malloc(sizeof(MLP));
    if (!net) { fprintf(stderr, "malloc failed for MLP\n"); exit(1); }

    net->B       = batch_size;
    net->W1_size = HIDDEN1_SIZE * INPUT_SIZE;
    net->W2_size = HIDDEN2_SIZE * HIDDEN1_SIZE;
    net->W3_size = HIDDEN3_SIZE * HIDDEN2_SIZE;
    net->W4_size = OUTPUT_SIZE  * HIDDEN3_SIZE;

    // ---- CPU: initialize weights with Xavier, biases with 0 ----
    float *h_W1 = (float*)malloc(net->W1_size * sizeof(float));
    float *h_b1 = (float*)calloc(HIDDEN1_SIZE, sizeof(float));
    float *h_W2 = (float*)malloc(net->W2_size * sizeof(float));
    float *h_b2 = (float*)calloc(HIDDEN2_SIZE, sizeof(float));
    float *h_W3 = (float*)malloc(net->W3_size * sizeof(float));
    float *h_b3 = (float*)calloc(HIDDEN3_SIZE, sizeof(float));
    float *h_W4 = (float*)malloc(net->W4_size * sizeof(float));
    float *h_b4 = (float*)calloc(OUTPUT_SIZE,  sizeof(float));

    xavier_init(h_W1, INPUT_SIZE,   HIDDEN1_SIZE);
    xavier_init(h_W2, HIDDEN1_SIZE, HIDDEN2_SIZE);
    xavier_init(h_W3, HIDDEN2_SIZE, HIDDEN3_SIZE);
    xavier_init(h_W4, HIDDEN3_SIZE, OUTPUT_SIZE);

    // ---- GPU: allocate parameter buffers and upload initialized values ----
    int B = net->B;
    cudaCheck(cudaMalloc(&net->d_W1, net->W1_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_b1, HIDDEN1_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_W2, net->W2_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_b2, HIDDEN2_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_W3, net->W3_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_b3, HIDDEN3_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_W4, net->W4_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_b4, OUTPUT_SIZE   * sizeof(float)));

    cudaCheck(cudaMemcpy(net->d_W1, h_W1, net->W1_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(net->d_b1, h_b1, HIDDEN1_SIZE  * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(net->d_W2, h_W2, net->W2_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(net->d_b2, h_b2, HIDDEN2_SIZE  * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(net->d_W3, h_W3, net->W3_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(net->d_b3, h_b3, HIDDEN3_SIZE  * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(net->d_W4, h_W4, net->W4_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(net->d_b4, h_b4, OUTPUT_SIZE   * sizeof(float), cudaMemcpyHostToDevice));

    free(h_W1); free(h_b1); free(h_W2); free(h_b2);
    free(h_W3); free(h_b3); free(h_W4); free(h_b4);

    // ---- GPU: velocity buffers (zero-initialized) ----
    cudaCheck(cudaMalloc(&net->d_vW1, net->W1_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_vb1, HIDDEN1_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_vW2, net->W2_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_vb2, HIDDEN2_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_vW3, net->W3_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_vb3, HIDDEN3_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_vW4, net->W4_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_vb4, OUTPUT_SIZE   * sizeof(float)));

    cudaCheck(cudaMemset(net->d_vW1, 0, net->W1_size * sizeof(float)));
    cudaCheck(cudaMemset(net->d_vb1, 0, HIDDEN1_SIZE  * sizeof(float)));
    cudaCheck(cudaMemset(net->d_vW2, 0, net->W2_size * sizeof(float)));
    cudaCheck(cudaMemset(net->d_vb2, 0, HIDDEN2_SIZE  * sizeof(float)));
    cudaCheck(cudaMemset(net->d_vW3, 0, net->W3_size * sizeof(float)));
    cudaCheck(cudaMemset(net->d_vb3, 0, HIDDEN3_SIZE  * sizeof(float)));
    cudaCheck(cudaMemset(net->d_vW4, 0, net->W4_size * sizeof(float)));
    cudaCheck(cudaMemset(net->d_vb4, 0, OUTPUT_SIZE   * sizeof(float)));

    // ---- GPU: activation / gradient buffers ----
    cudaCheck(cudaMalloc(&net->d_inp,    B * INPUT_SIZE   * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_h1_pre, B * HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_h1,     B * HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_h2_pre, B * HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_h2,     B * HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_h3_pre, B * HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_h3,     B * HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_logits, B * OUTPUT_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_probs,  B * OUTPUT_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_labels, B * sizeof(int)));
    cudaCheck(cudaMalloc(&net->d_losses, B * sizeof(float)));

    cudaCheck(cudaMalloc(&net->d_dlogits,  B * OUTPUT_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dh3,      B * HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dh3_pre,  B * HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dh2,      B * HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dh2_pre,  B * HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dh1,      B * HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dh1_pre,  B * HIDDEN1_SIZE * sizeof(float)));

    cudaCheck(cudaMalloc(&net->d_dW1, net->W1_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_db1, HIDDEN1_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dW2, net->W2_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_db2, HIDDEN2_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dW3, net->W3_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_db3, HIDDEN3_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_dW4, net->W4_size * sizeof(float)));
    cudaCheck(cudaMalloc(&net->d_db4, OUTPUT_SIZE   * sizeof(float)));

    return net;
}

// ----------------------------------------------------------------------------
// mlp_free  -  release all GPU buffers and the struct
// ----------------------------------------------------------------------------
void mlp_free(MLP* net) {
    cudaFree(net->d_W1);  cudaFree(net->d_b1);
    cudaFree(net->d_W2);  cudaFree(net->d_b2);
    cudaFree(net->d_W3);  cudaFree(net->d_b3);
    cudaFree(net->d_W4);  cudaFree(net->d_b4);

    cudaFree(net->d_vW1); cudaFree(net->d_vb1);
    cudaFree(net->d_vW2); cudaFree(net->d_vb2);
    cudaFree(net->d_vW3); cudaFree(net->d_vb3);
    cudaFree(net->d_vW4); cudaFree(net->d_vb4);

    cudaFree(net->d_inp);
    cudaFree(net->d_h1_pre); cudaFree(net->d_h1);
    cudaFree(net->d_h2_pre); cudaFree(net->d_h2);
    cudaFree(net->d_h3_pre); cudaFree(net->d_h3);
    cudaFree(net->d_logits); cudaFree(net->d_probs);
    cudaFree(net->d_labels); cudaFree(net->d_losses);

    cudaFree(net->d_dlogits);
    cudaFree(net->d_dh3);    cudaFree(net->d_dh3_pre);
    cudaFree(net->d_dh2);    cudaFree(net->d_dh2_pre);
    cudaFree(net->d_dh1);    cudaFree(net->d_dh1_pre);

    cudaFree(net->d_dW1); cudaFree(net->d_db1);
    cudaFree(net->d_dW2); cudaFree(net->d_db2);
    cudaFree(net->d_dW3); cudaFree(net->d_db3);
    cudaFree(net->d_dW4); cudaFree(net->d_db4);

    free(net);
}

// ----------------------------------------------------------------------------
// mlp_forward  -  upload one batch to GPU and run the full forward pass
// ----------------------------------------------------------------------------
float mlp_forward(MLP* net, const float* h_images, const int* h_labels) {
    int B = net->B;

    // Upload batch to GPU
    cudaCheck(cudaMemcpy(net->d_inp,    h_images,
        B * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(net->d_labels, h_labels,
        B * sizeof(int), cudaMemcpyHostToDevice));

    // Layer 1: Linear(784->256) + ReLU
    matmul_forward<<<make_grid2d(B, HIDDEN1_SIZE), k_block2d>>>(
        net->d_inp, net->d_W1, net->d_b1,
        net->d_h1_pre, B, INPUT_SIZE, HIDDEN1_SIZE);
    cudaCheck(cudaMemcpy(net->d_h1, net->d_h1_pre,
        B * HIDDEN1_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
    relu_forward<<<CEIL_DIV(B * HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_h1, B * HIDDEN1_SIZE);

    // Layer 2: Linear(256->128) + ReLU
    matmul_forward<<<make_grid2d(B, HIDDEN2_SIZE), k_block2d>>>(
        net->d_h1, net->d_W2, net->d_b2,
        net->d_h2_pre, B, HIDDEN1_SIZE, HIDDEN2_SIZE);
    cudaCheck(cudaMemcpy(net->d_h2, net->d_h2_pre,
        B * HIDDEN2_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
    relu_forward<<<CEIL_DIV(B * HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_h2, B * HIDDEN2_SIZE);

    // Layer 3: Linear(128->64) + ReLU
    matmul_forward<<<make_grid2d(B, HIDDEN3_SIZE), k_block2d>>>(
        net->d_h2, net->d_W3, net->d_b3,
        net->d_h3_pre, B, HIDDEN2_SIZE, HIDDEN3_SIZE);
    cudaCheck(cudaMemcpy(net->d_h3, net->d_h3_pre,
        B * HIDDEN3_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
    relu_forward<<<CEIL_DIV(B * HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_h3, B * HIDDEN3_SIZE);

    // Layer 4: Linear(64->10) -> raw logits
    matmul_forward<<<make_grid2d(B, OUTPUT_SIZE), k_block2d>>>(
        net->d_h3, net->d_W4, net->d_b4,
        net->d_logits, B, HIDDEN3_SIZE, OUTPUT_SIZE);

    // Softmax + Cross-Entropy
    softmax_forward<<<B, BLOCK_SIZE>>>(net->d_probs, net->d_logits, B, OUTPUT_SIZE);
    cudaCheck(cudaMemset(net->d_losses, 0, B * sizeof(float)));
    cross_entropy_loss_and_grad<<<B, BLOCK_SIZE>>>(
        net->d_probs, net->d_labels,
        net->d_losses, net->d_dlogits,
        B, OUTPUT_SIZE);

    // Read losses back and average them
    float* h_losses = (float*)malloc(B * sizeof(float));
    cudaCheck(cudaMemcpy(h_losses, net->d_losses,
        B * sizeof(float), cudaMemcpyDeviceToHost));
    float total = 0.0f;
    for (int i = 0; i < B; i++) total += h_losses[i];
    free(h_losses);
    return total / (float)B;
}

// ----------------------------------------------------------------------------
// mlp_backward  -  compute all gradients (must follow mlp_forward)
// ----------------------------------------------------------------------------
void mlp_backward(MLP* net) {
    int B = net->B;

    // --- Layer 4 backward ---
    matmul_backward_weight<<<make_grid2d(OUTPUT_SIZE, HIDDEN3_SIZE), k_block2d>>>(
        net->d_dW4, net->d_dlogits, net->d_h3, B, HIDDEN3_SIZE, OUTPUT_SIZE);
    matmul_backward_bias<<<CEIL_DIV(OUTPUT_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_db4, net->d_dlogits, B, OUTPUT_SIZE);
    matmul_backward_input<<<make_grid2d(B, HIDDEN3_SIZE), k_block2d>>>(
        net->d_dh3, net->d_dlogits, net->d_W4, B, HIDDEN3_SIZE, OUTPUT_SIZE);

    // ReLU backward for layer 3
    relu_backward<<<CEIL_DIV(B * HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_dh3_pre, net->d_dh3, net->d_h3_pre, B * HIDDEN3_SIZE);

    // --- Layer 3 backward ---
    matmul_backward_weight<<<make_grid2d(HIDDEN3_SIZE, HIDDEN2_SIZE), k_block2d>>>(
        net->d_dW3, net->d_dh3_pre, net->d_h2, B, HIDDEN2_SIZE, HIDDEN3_SIZE);
    matmul_backward_bias<<<CEIL_DIV(HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_db3, net->d_dh3_pre, B, HIDDEN3_SIZE);
    matmul_backward_input<<<make_grid2d(B, HIDDEN2_SIZE), k_block2d>>>(
        net->d_dh2, net->d_dh3_pre, net->d_W3, B, HIDDEN2_SIZE, HIDDEN3_SIZE);

    // ReLU backward for layer 2
    relu_backward<<<CEIL_DIV(B * HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_dh2_pre, net->d_dh2, net->d_h2_pre, B * HIDDEN2_SIZE);

    // --- Layer 2 backward ---
    matmul_backward_weight<<<make_grid2d(HIDDEN2_SIZE, HIDDEN1_SIZE), k_block2d>>>(
        net->d_dW2, net->d_dh2_pre, net->d_h1, B, HIDDEN1_SIZE, HIDDEN2_SIZE);
    matmul_backward_bias<<<CEIL_DIV(HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_db2, net->d_dh2_pre, B, HIDDEN2_SIZE);
    matmul_backward_input<<<make_grid2d(B, HIDDEN1_SIZE), k_block2d>>>(
        net->d_dh1, net->d_dh2_pre, net->d_W2, B, HIDDEN1_SIZE, HIDDEN2_SIZE);

    // ReLU backward for layer 1
    relu_backward<<<CEIL_DIV(B * HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_dh1_pre, net->d_dh1, net->d_h1_pre, B * HIDDEN1_SIZE);

    // --- Layer 1 backward ---
    matmul_backward_weight<<<make_grid2d(HIDDEN1_SIZE, INPUT_SIZE), k_block2d>>>(
        net->d_dW1, net->d_dh1_pre, net->d_inp, B, INPUT_SIZE, HIDDEN1_SIZE);
    matmul_backward_bias<<<CEIL_DIV(HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_db1, net->d_dh1_pre, B, HIDDEN1_SIZE);
    // (no need to propagate gradients back into d_inp - it is the raw pixel data)
}

// ----------------------------------------------------------------------------
// mlp_update  -  SGD with momentum for all parameters
// ----------------------------------------------------------------------------
void mlp_update(MLP* net, float lr, float momentum) {
    // Layer 1
    sgd_update<<<CEIL_DIV(net->W1_size, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_W1, net->d_vW1, net->d_dW1, lr, momentum, net->W1_size);
    sgd_update<<<CEIL_DIV(HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_b1, net->d_vb1, net->d_db1, lr, momentum, HIDDEN1_SIZE);
    // Layer 2
    sgd_update<<<CEIL_DIV(net->W2_size, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_W2, net->d_vW2, net->d_dW2, lr, momentum, net->W2_size);
    sgd_update<<<CEIL_DIV(HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_b2, net->d_vb2, net->d_db2, lr, momentum, HIDDEN2_SIZE);
    // Layer 3
    sgd_update<<<CEIL_DIV(net->W3_size, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_W3, net->d_vW3, net->d_dW3, lr, momentum, net->W3_size);
    sgd_update<<<CEIL_DIV(HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_b3, net->d_vb3, net->d_db3, lr, momentum, HIDDEN3_SIZE);
    // Layer 4
    sgd_update<<<CEIL_DIV(net->W4_size, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_W4, net->d_vW4, net->d_dW4, lr, momentum, net->W4_size);
    sgd_update<<<CEIL_DIV(OUTPUT_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_b4, net->d_vb4, net->d_db4, lr, momentum, OUTPUT_SIZE);
}

// ----------------------------------------------------------------------------
// mlp_evaluate  -  forward-only pass, returns number of correct predictions
// ----------------------------------------------------------------------------
int mlp_evaluate(MLP* net, const float* h_images, const int* h_labels) {
    int B = net->B;

    // Upload batch (no labels needed for the forward pass itself)
    cudaCheck(cudaMemcpy(net->d_inp, h_images,
        B * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    // Forward pass (layers 1-4 + softmax)
    matmul_forward<<<make_grid2d(B, HIDDEN1_SIZE), k_block2d>>>(
        net->d_inp, net->d_W1, net->d_b1,
        net->d_h1_pre, B, INPUT_SIZE, HIDDEN1_SIZE);
    cudaCheck(cudaMemcpy(net->d_h1, net->d_h1_pre,
        B * HIDDEN1_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
    relu_forward<<<CEIL_DIV(B * HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_h1, B * HIDDEN1_SIZE);

    matmul_forward<<<make_grid2d(B, HIDDEN2_SIZE), k_block2d>>>(
        net->d_h1, net->d_W2, net->d_b2,
        net->d_h2_pre, B, HIDDEN1_SIZE, HIDDEN2_SIZE);
    cudaCheck(cudaMemcpy(net->d_h2, net->d_h2_pre,
        B * HIDDEN2_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
    relu_forward<<<CEIL_DIV(B * HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_h2, B * HIDDEN2_SIZE);

    matmul_forward<<<make_grid2d(B, HIDDEN3_SIZE), k_block2d>>>(
        net->d_h2, net->d_W3, net->d_b3,
        net->d_h3_pre, B, HIDDEN2_SIZE, HIDDEN3_SIZE);
    cudaCheck(cudaMemcpy(net->d_h3, net->d_h3_pre,
        B * HIDDEN3_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
    relu_forward<<<CEIL_DIV(B * HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
        net->d_h3, B * HIDDEN3_SIZE);

    matmul_forward<<<make_grid2d(B, OUTPUT_SIZE), k_block2d>>>(
        net->d_h3, net->d_W4, net->d_b4,
        net->d_logits, B, HIDDEN3_SIZE, OUTPUT_SIZE);
    softmax_forward<<<B, BLOCK_SIZE>>>(net->d_probs, net->d_logits, B, OUTPUT_SIZE);

    // Argmax on CPU
    float* h_probs = (float*)malloc(B * OUTPUT_SIZE * sizeof(float));
    cudaCheck(cudaMemcpy(h_probs, net->d_probs,
        B * OUTPUT_SIZE * sizeof(float), cudaMemcpyDeviceToHost));

    int correct = 0;
    for (int i = 0; i < B; i++) {
        int pred = 0;
        for (int c = 1; c < OUTPUT_SIZE; c++) {
            if (h_probs[i * OUTPUT_SIZE + c] > h_probs[i * OUTPUT_SIZE + pred])
                pred = c;
        }
        if (pred == h_labels[i]) correct++;
    }
    free(h_probs);
    return correct;
}
