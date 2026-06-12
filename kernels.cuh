/*
 * kernels.cuh  -  CUDA kernel declarations (and xavier_init helper).
 *
 * All __global__ functions that run on the GPU live here.
 * Include this header wherever you need to launch kernels.
 *
 * HOW THE KERNELS FIT TOGETHER:
 *   Forward pass  : matmul_forward -> relu_forward -> softmax_forward
 *                   -> cross_entropy_loss_and_grad
 *   Backward pass : relu_backward -> matmul_backward_{weight,bias,input}
 *   Optimizer     : sgd_update
 */

#ifndef KERNELS_CUH
#define KERNELS_CUH

#include <math.h>
#include <cuda_runtime.h>

// ============================================================================
// 3a. KERNEL: Matrix Multiply Forward Pass
//
// Computes:  out = inp * W^T + b
//   - inp  shape: [batch_size x in_features]
//   - W    shape: [out_features x in_features]
//   - b    shape: [out_features]
//   - out  shape: [batch_size x out_features]
//
// Each GPU thread computes ONE element of 'out'.
// Thread at (row, col) computes out[row][col] = dot(inp[row], W[col]) + b[col]
// ============================================================================
__global__ void matmul_forward(
    const float* inp,   // input activations  [B x in_f]
    const float* W,     // weight matrix       [out_f x in_f]
    const float* b,     // bias vector         [out_f]
    float*       out,   // output activations  [B x out_f]
    int B,              // batch size
    int in_f,           // input features
    int out_f           // output features
);

// ============================================================================
// 3b. KERNEL: ReLU Forward
//
// ReLU(x) = max(0, x), applied element-wise in-place.
// Pattern inspired by llm.c's gelu.cuh activation kernels.
// ============================================================================
__global__ void relu_forward(
    float* x,    // activation array (modified in-place)
    int    N     // total number of elements
);

// ============================================================================
// 3c. KERNEL: ReLU Backward
//
// The gradient of ReLU:
//   d_inp[i] = d_out[i]  if pre_relu[i] > 0
//              0          otherwise
//
// 'pre_relu' is the value BEFORE ReLU was applied (must be cached from fwd).
// ============================================================================
__global__ void relu_backward(
    float*       d_inp,     // gradient flowing back to the previous layer [N]
    const float* d_out,     // gradient coming from the next layer          [N]
    const float* pre_relu,  // the values before ReLU was applied           [N]
    int          N
);

// ============================================================================
// 3d. KERNEL: Softmax Forward (numerically stable)
//
// Softmax(x_i) = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))
//
// One thread per sample: each thread computes the full softmax for its row.
// This is efficient for small C (e.g. C=10 classes) and avoids the broken
// atomicMax((int*)&f) trick, which only works for non-negative floats.
//
// Launch config: <<<CEIL_DIV(B, BLOCK_SIZE), BLOCK_SIZE>>>
// ============================================================================
__global__ void softmax_forward(
    float*       probs,   // output probabilities [B x C]
    const float* logits,  // input logits         [B x C]
    int B,                // batch size
    int C                 // number of classes
);

// ============================================================================
// 3e. KERNEL: Cross-Entropy Loss + Gradient of Logits
//
// Loss:       L = -log( softmax(logits)[true_label] )
// Gradient:   d_logits[i] = probs[i] - (i == label ? 1 : 0),  scaled by 1/B
//
// Pattern inspired by llm.c's fused_classifier.cuh.
// Each CUDA block handles one sample.
// ============================================================================
__global__ void cross_entropy_loss_and_grad(
    const float* probs,    // softmax probabilities [B x C]
    const int*   labels,   // ground truth labels   [B]
    float*       losses,   // per-sample loss       [B]  (output)
    float*       d_logits, // gradient of logits    [B x C] (output)
    int B,
    int C
);

// ============================================================================
// 3f-i. KERNEL: Gradient w.r.t. Weights
//
// dW[col, k] = sum over rows of (d_out[row, col] * inp[row, k])
// ============================================================================
__global__ void matmul_backward_weight(
    float*       dW,    // gradient of weight [out_f x in_f]
    const float* d_out, // gradient from next layer [B x out_f]
    const float* inp,   // saved input from forward pass [B x in_f]
    int B, int in_f, int out_f
);

// ============================================================================
// 3f-ii. KERNEL: Gradient w.r.t. Biases
//
// db[col] = sum over rows of d_out[row, col]
// ============================================================================
__global__ void matmul_backward_bias(
    float*       db,    // gradient of bias [out_f]
    const float* d_out, // gradient from next layer [B x out_f]
    int B, int out_f
);

// ============================================================================
// 3f-iii. KERNEL: Gradient w.r.t. Inputs
//
// d_inp[row, k] = sum over col of (d_out[row, col] * W[col, k])
// ============================================================================
__global__ void matmul_backward_input(
    float*       d_inp, // gradient w.r.t. input [B x in_f]
    const float* d_out, // gradient from next layer [B x out_f]
    const float* W,     // weight matrix [out_f x in_f]
    int B, int in_f, int out_f
);

// ============================================================================
// 3g. KERNEL: SGD Update with Momentum
//
// velocity = momentum * velocity - lr * gradient
// parameter = parameter + velocity
// ============================================================================
__global__ void sgd_update(
    float*       param,    // weight/bias to update [N]
    float*       velocity, // momentum buffer        [N]
    const float* grad,     // computed gradient      [N]
    float lr,              // learning rate
    float momentum,        // momentum coefficient (e.g. 0.9)
    int N
);

// ============================================================================
// 4. CPU HELPER: Xavier/Glorot uniform weight initialization
//
// W ~ Uniform(-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out)))
//
// Keeps activation variance roughly equal across layers, preventing
// vanishing or exploding gradients at the start of training.
// ============================================================================
void xavier_init(float* W, int fan_in, int fan_out);

#endif // KERNELS_CUH
