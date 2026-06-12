/*
 * mlp.cu  -  Simple 4-layer MLP for MNIST in C/CUDA
 *
 * Architecture:
 *   Input(784) -> Linear(784->256) -> ReLU
 *              -> Linear(256->128) -> ReLU
 *              -> Linear(128->64)  -> ReLU
 *              -> Linear(64->10)   -> Softmax
 *
 * Loss:   Cross-Entropy
 * Optimizer: SGD with momentum
 *
 * HOW THIS FILE IS ORGANIZED:
 *   1. Includes & defines
 *   2. CUDA error checking helper
 *   3. CUDA Kernels (the functions that run on the GPU)
 *      a. matmul_forward     - matrix multiply + bias add
 *      b. relu_forward       - ReLU activation  (borrowed pattern from llm.c)
 *      c. relu_backward      - ReLU gradient
 *      d. softmax_forward    - numerically stable Softmax (borrowed from llm.c)
 *      e. cross_entropy_loss - loss + gradient of logits
 *      f. matmul_backward_*  - gradients for weights, biases, inputs
 *      g. sgd_update         - weight update with momentum
 *   4. Helper: random weight initialization on CPU
 *   5. main() - load data, set up network, training loop, evaluation
 *
 * IMPORTANT NOTES FOR BEGINNERS:
 *   - "__global__" means: this function runs on the GPU, called from CPU
 *   - "__device__" means: this function runs on the GPU, called from GPU only
 *   - blockIdx, threadIdx: built-in variables telling a thread "who am I?"
 *   - cudaMalloc: allocates memory on GPU (like malloc but on GPU)
 *   - cudaMemcpy: copies data between CPU and GPU
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#include "mnist_loader.h"

// ============================================================================
// 1. DEFINES & CONSTANTS
// ============================================================================

// Network dimensions
#define INPUT_SIZE   784    // 28*28 pixels
#define HIDDEN1_SIZE 256    // 1st hidden layer neurons
#define HIDDEN2_SIZE 128    // 2nd hidden layer neurons
#define HIDDEN3_SIZE 64     // 3rd hidden layer neurons
#define OUTPUT_SIZE  10     // 10 digit classes (0-9)

// Training hyperparameters
#define BATCH_SIZE   128    // number of samples per gradient update
#define LEARNING_RATE 0.01f // how big each gradient step is
#define MOMENTUM     0.9f   // SGD momentum coefficient
#define NUM_EPOCHS   10     // how many times we pass through the full dataset

// Block size for 1-D GPU kernels (must be a power of 2, ≤1024)
#define BLOCK_SIZE   256

// Convenience macro: compute how many blocks we need to cover N elements
// e.g. CEIL_DIV(1000, 256) = 4  (3 full blocks + 1 partial)
// Directly borrowed from llm.c's cuda_common.h
#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

// ============================================================================
// 2. CUDA ERROR CHECKING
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

// ============================================================================
// 3a. KERNEL: Matrix Multiply Forward Pass
//
// Computes:  out = inp * W^T + b
//   - inp  shape: [batch_size x in_features]
//   - W    shape: [out_features x in_features]
//   - b    shape: [out_features]
//   - out  shape: [batch_size x out_features]
//
// Each GPU thread is responsible for computing ONE element of 'out'.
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
) {
    // Which output element does this thread compute?
    // We lay the output matrix out in row-major order:
    //   out[row * out_f + col]
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // which sample in the batch
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // which output neuron

    // Guard: don't go out of bounds
    if (row >= B || col >= out_f) return;

    // Compute the dot product of inp[row] with W[col]
    float sum = 0.0f;
    for (int k = 0; k < in_f; k++) {
        // inp[row, k]  = inp[row * in_f + k]
        // W[col, k]    = W[col * in_f + k]
        sum += inp[row * in_f + k] * W[col * in_f + k];
    }
    sum += b[col];  // add bias

    out[row * out_f + col] = sum;
}

// ============================================================================
// 3b. KERNEL: ReLU Forward
//
// ReLU(x) = max(0, x)
//
// Applied element-wise to the entire activation array.
// Pattern inspired by llm.c's gelu.cuh activation kernels.
// ============================================================================
__global__ void relu_forward(
    float* x,    // activation array (modified in-place)
    int    N     // total number of elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // ReLU: pass positive values through, clip negatives to 0
        x[idx] = (x[idx] > 0.0f) ? x[idx] : 0.0f;
    }
}

// ============================================================================
// 3c. KERNEL: ReLU Backward
//
// The gradient of ReLU is:
//   dReLU/dx = 1  if x > 0
//              0  if x <= 0
//
// By the chain rule, the gradient that flows back through ReLU is:
//   d_inp[i] = d_out[i]  if pre_relu[i] > 0
//              0          otherwise
//
// 'pre_relu' is the value BEFORE we applied ReLU (we must cache it).
// ============================================================================
__global__ void relu_backward(
    float*       d_inp,     // gradient flowing back to the previous layer [N]
    const float* d_out,     // gradient coming from the next layer          [N]
    const float* pre_relu,  // the values before ReLU was applied           [N]
    int          N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // If the neuron was active (positive), pass the gradient through.
        // If the neuron was dead (≤0), the gradient is zero.
        d_inp[idx] = (pre_relu[idx] > 0.0f) ? d_out[idx] : 0.0f;
    }
}

// ============================================================================
// 3d. KERNEL: Softmax Forward (numerically stable)
//
// Softmax(x_i) = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))
//
// Subtracting max(x) before exp() prevents overflow (e.g., exp(1000) = inf).
// This is the standard "numerically stable softmax" trick.
// The idea for the stability trick is borrowed from llm.c's fused_classifier.cuh.
//
// Each CUDA block handles one sample (one row of the logits matrix).
// ============================================================================
__global__ void softmax_forward(
    float*       probs,   // output probabilities [B x C]
    const float* logits,  // input logits         [B x C]
    int B,                // batch size
    int C                 // number of classes
) {
    // Each block handles one sample
    int sample = blockIdx.x;
    if (sample >= B) return;

    // Pointer to this sample's logits and probs
    const float* logit_row = logits + sample * C;
    float*       prob_row  = probs  + sample * C;

    // Step 1: Find the maximum logit in this row (for numerical stability)
    float max_val = -1e30f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        if (logit_row[i] > max_val) max_val = logit_row[i];
    }
    // Reduce max across all threads in this block using shared memory
    __shared__ float shared_max;
    if (threadIdx.x == 0) shared_max = -1e30f;
    __syncthreads();
    atomicMax((int*)&shared_max, __float_as_int(max_val));  // atomic max trick
    __syncthreads();
    max_val = shared_max;

    // Step 2: Compute exp(logit - max) and accumulate the sum
    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = 0.0f;
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float e = expf(logit_row[i] - max_val);
        prob_row[i] = e;   // temporarily store exp values
        local_sum += e;
    }
    atomicAdd(&shared_sum, local_sum);
    __syncthreads();

    // Step 3: Normalize by the sum to get proper probabilities
    float inv_sum = 1.0f / shared_sum;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        prob_row[i] *= inv_sum;
    }
}

// ============================================================================
// 3e. KERNEL: Cross-Entropy Loss + Gradient of Logits
//
// Cross-Entropy Loss:  L = -log( softmax(logits)[true_label] )
//
// The gradient of cross-entropy + softmax w.r.t. logits simplifies nicely to:
//   d_logits[i] = probs[i] - 1  if i == true_label
//                 probs[i]       otherwise
//
// This is the most elegant result in neural net backprop! (proof via chain rule)
// Pattern inspired by llm.c's fused_classifier.cuh.
//
// Each CUDA block handles one sample.
// ============================================================================
__global__ void cross_entropy_loss_and_grad(
    const float* probs,    // softmax probabilities [B x C]
    const int*   labels,   // ground truth labels   [B]
    float*       losses,   // per-sample loss       [B]  (output)
    float*       d_logits, // gradient of logits    [B x C] (output)
    int B,
    int C
) {
    int sample = blockIdx.x;
    if (sample >= B) return;

    const float* prob_row   = probs    + sample * C;
    float*       d_logit_row = d_logits + sample * C;
    int          label       = labels[sample];

    // Compute the loss for this sample: -log(prob[true_label])
    // Only one thread needs to do this write
    if (threadIdx.x == 0) {
        float p = prob_row[label];
        // Clamp to avoid log(0) = -inf
        losses[sample] = -logf(p + 1e-7f);
    }

    // Compute gradient:  d_logit[i] = prob[i] - (i == label ? 1 : 0)
    // Scaled by 1/B so the gradient is averaged over the batch
    float scale = 1.0f / (float)B;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float indicator = (i == label) ? 1.0f : 0.0f;
        d_logit_row[i] = (prob_row[i] - indicator) * scale;
    }
}

// ============================================================================
// 3f-i. KERNEL: Gradient w.r.t. Weights
//
// Forward was:  out = inp * W^T + b
// Gradient:     dW[col, k] += d_out[row, col] * inp[row, k]
//               (summed over all samples in the batch)
//
// Each thread computes the gradient for one (col, k) pair.
// ============================================================================
__global__ void matmul_backward_weight(
    float*       dW,        // gradient of weight [out_f x in_f]
    const float* d_out,     // gradient from next layer [B x out_f]
    const float* inp,       // saved input from forward pass [B x in_f]
    int B, int in_f, int out_f
) {
    int col = blockIdx.y * blockDim.y + threadIdx.y;  // output neuron index
    int k   = blockIdx.x * blockDim.x + threadIdx.x;  // input feature index

    if (col >= out_f || k >= in_f) return;

    float grad = 0.0f;
    // Sum over all samples in the batch
    for (int row = 0; row < B; row++) {
        grad += d_out[row * out_f + col] * inp[row * in_f + k];
    }
    dW[col * in_f + k] = grad;
}

// ============================================================================
// 3f-ii. KERNEL: Gradient w.r.t. Biases
//
// Gradient:  db[col] = sum over rows of d_out[row, col]
// ============================================================================
__global__ void matmul_backward_bias(
    float*       db,     // gradient of bias [out_f]
    const float* d_out,  // gradient from next layer [B x out_f]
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

// ============================================================================
// 3f-iii. KERNEL: Gradient w.r.t. Inputs (to propagate further back)
//
// Forward was:   out = inp * W^T
// Backward:      d_inp[row, k] = sum over col of (d_out[row, col] * W[col, k])
//
// Each thread computes the gradient for one (row, k) element.
// ============================================================================
__global__ void matmul_backward_input(
    float*       d_inp,  // gradient w.r.t. input [B x in_f]
    const float* d_out,  // gradient from next layer [B x out_f]
    const float* W,      // weight matrix [out_f x in_f]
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

// ============================================================================
// 3g. KERNEL: SGD Update with Momentum
//
// SGD with momentum update rules:
//   velocity = momentum * velocity - lr * gradient
//   parameter = parameter + velocity
//
// Momentum helps the optimizer "build up speed" in consistent gradient directions
// and dampens oscillations. This is a standard optimization trick.
// ============================================================================
__global__ void sgd_update(
    float* param,      // weight/bias to update [N]
    float* velocity,   // momentum buffer        [N]
    const float* grad, // computed gradient      [N]
    float lr,          // learning rate
    float momentum,    // momentum coefficient (e.g. 0.9)
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    velocity[idx] = momentum * velocity[idx] - lr * grad[idx];
    param[idx]   += velocity[idx];
}

// ============================================================================
// 4. CPU HELPER: Initialize weights with Xavier/Glorot uniform distribution
//
// Xavier initialization: weights ~ Uniform(-sqrt(6/(fan_in+fan_out)),
//                                           +sqrt(6/(fan_in+fan_out)))
//
// This keeps the variance of activations roughly equal across layers,
// preventing vanishing or exploding gradients at the start of training.
// ============================================================================
void xavier_init(float* W, int fan_in, int fan_out) {
    float limit = sqrtf(6.0f / (float)(fan_in + fan_out));
    for (int i = 0; i < fan_in * fan_out; i++) {
        // rand() gives [0, RAND_MAX]; map to [-limit, +limit]
        W[i] = ((float)rand() / (float)RAND_MAX) * 2.0f * limit - limit;
    }
}

// ============================================================================
// 5. MAIN - Training Loop
// ============================================================================
int main() {
    srand(42);  // fix random seed for reproducibility

    // ------------------------------------------------------------------------
    // 5a. Load MNIST Dataset
    // ------------------------------------------------------------------------
    int n_train, n_test, img_size_train, img_size_test, n_train_labels, n_test_labels;

    float* h_train_images = load_mnist_images(
        "train-images.idx3-ubyte", &n_train, &img_size_train);
    int*   h_train_labels = load_mnist_labels(
        "train-labels.idx1-ubyte", &n_train_labels);
    float* h_test_images  = load_mnist_images(
        "t10k-images.idx3-ubyte", &n_test, &img_size_test);
    int*   h_test_labels  = load_mnist_labels(
        "t10k-labels.idx1-ubyte", &n_test_labels);

    printf("\nDataset: %d training, %d test samples. Image size: %d\n\n",
           n_train, n_test, INPUT_SIZE);

    // ------------------------------------------------------------------------
    // 5b. Allocate & Initialize Weights on CPU, then Copy to GPU
    //
    // We have 4 linear layers, each with a weight matrix W and bias vector b.
    // Naming: W1/b1, W2/b2, W3/b3, W4/b4
    // ------------------------------------------------------------------------

    // Layer 1: 784 -> 256
    int W1_size = HIDDEN1_SIZE * INPUT_SIZE;
    int W2_size = HIDDEN2_SIZE * HIDDEN1_SIZE;
    int W3_size = HIDDEN3_SIZE * HIDDEN2_SIZE;
    int W4_size = OUTPUT_SIZE  * HIDDEN3_SIZE;

    // Allocate on CPU
    float *h_W1 = (float*)malloc(W1_size * sizeof(float));
    float *h_b1 = (float*)calloc(HIDDEN1_SIZE, sizeof(float)); // zero-init biases
    float *h_W2 = (float*)malloc(W2_size * sizeof(float));
    float *h_b2 = (float*)calloc(HIDDEN2_SIZE, sizeof(float));
    float *h_W3 = (float*)malloc(W3_size * sizeof(float));
    float *h_b3 = (float*)calloc(HIDDEN3_SIZE, sizeof(float));
    float *h_W4 = (float*)malloc(W4_size * sizeof(float));
    float *h_b4 = (float*)calloc(OUTPUT_SIZE, sizeof(float));

    // Xavier initialization for all weight matrices
    xavier_init(h_W1, INPUT_SIZE,   HIDDEN1_SIZE);
    xavier_init(h_W2, HIDDEN1_SIZE, HIDDEN2_SIZE);
    xavier_init(h_W3, HIDDEN2_SIZE, HIDDEN3_SIZE);
    xavier_init(h_W4, HIDDEN3_SIZE, OUTPUT_SIZE);

    // Allocate on GPU (device)
    float *d_W1, *d_b1, *d_W2, *d_b2, *d_W3, *d_b3, *d_W4, *d_b4;
    cudaCheck(cudaMalloc(&d_W1, W1_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_b1, HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_W2, W2_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_b2, HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_W3, W3_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_b3, HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_W4, W4_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_b4, OUTPUT_SIZE * sizeof(float)));

    // Copy initialized weights from CPU -> GPU
    // cudaMemcpyHostToDevice = "source is CPU, destination is GPU"
    cudaCheck(cudaMemcpy(d_W1, h_W1, W1_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_b1, h_b1, HIDDEN1_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_W2, h_W2, W2_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_b2, h_b2, HIDDEN2_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_W3, h_W3, W3_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_b3, h_b3, HIDDEN3_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_W4, h_W4, W4_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_b4, h_b4, OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    // ------------------------------------------------------------------------
    // 5c. Allocate GPU buffers for forward pass activations & backward gradients
    //
    // We need to SAVE the intermediate activations during the forward pass
    // so we can use them in the backward pass (the chain rule needs them).
    // ------------------------------------------------------------------------
    int B = BATCH_SIZE;

    // Forward pass activation buffers (one per layer output)
    float *d_inp;           // current batch input  [B x INPUT_SIZE]
    float *d_h1_pre, *d_h1; // layer 1: before and after ReLU [B x HIDDEN1_SIZE]
    float *d_h2_pre, *d_h2; // layer 2
    float *d_h3_pre, *d_h3; // layer 3
    float *d_logits;        // layer 4 output (before softmax) [B x OUTPUT_SIZE]
    float *d_probs;         // softmax probabilities [B x OUTPUT_SIZE]

    cudaCheck(cudaMalloc(&d_inp,    B * INPUT_SIZE   * sizeof(float)));
    cudaCheck(cudaMalloc(&d_h1_pre, B * HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_h1,     B * HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_h2_pre, B * HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_h2,     B * HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_h3_pre, B * HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_h3,     B * HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_logits, B * OUTPUT_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&d_probs,  B * OUTPUT_SIZE  * sizeof(float)));

    // Labels and losses
    int   *d_labels;
    float *d_losses;
    cudaCheck(cudaMalloc(&d_labels, B * sizeof(int)));
    cudaCheck(cudaMalloc(&d_losses, B * sizeof(float)));

    // Backward pass gradient buffers (same shape as corresponding forward buffer)
    float *d_dlogits, *d_dh3, *d_dh3_pre, *d_dh2, *d_dh2_pre, *d_dh1, *d_dh1_pre;
    float *d_dW1, *d_db1, *d_dW2, *d_db2, *d_dW3, *d_db3, *d_dW4, *d_db4;

    cudaCheck(cudaMalloc(&d_dlogits,  B * OUTPUT_SIZE  * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dh3,      B * HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dh3_pre,  B * HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dh2,      B * HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dh2_pre,  B * HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dh1,      B * HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dh1_pre,  B * HIDDEN1_SIZE * sizeof(float)));

    cudaCheck(cudaMalloc(&d_dW1, W1_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_db1, HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dW2, W2_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_db2, HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dW3, W3_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_db3, HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dW4, W4_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_db4, OUTPUT_SIZE * sizeof(float)));

    // Momentum velocity buffers (initialized to zero)
    float *d_vW1, *d_vb1, *d_vW2, *d_vb2, *d_vW3, *d_vb3, *d_vW4, *d_vb4;
    cudaCheck(cudaMalloc(&d_vW1, W1_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_vb1, HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_vW2, W2_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_vb2, HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_vW3, W3_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_vb3, HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMalloc(&d_vW4, W4_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_vb4, OUTPUT_SIZE * sizeof(float)));

    // Zero-initialize velocities
    cudaCheck(cudaMemset(d_vW1, 0, W1_size * sizeof(float)));
    cudaCheck(cudaMemset(d_vb1, 0, HIDDEN1_SIZE * sizeof(float)));
    cudaCheck(cudaMemset(d_vW2, 0, W2_size * sizeof(float)));
    cudaCheck(cudaMemset(d_vb2, 0, HIDDEN2_SIZE * sizeof(float)));
    cudaCheck(cudaMemset(d_vW3, 0, W3_size * sizeof(float)));
    cudaCheck(cudaMemset(d_vb3, 0, HIDDEN3_SIZE * sizeof(float)));
    cudaCheck(cudaMemset(d_vW4, 0, W4_size * sizeof(float)));
    cudaCheck(cudaMemset(d_vb4, 0, OUTPUT_SIZE * sizeof(float)));

    // Temporary CPU buffer to read losses back
    float* h_losses = (float*)malloc(B * sizeof(float));

    // ------------------------------------------------------------------------
    // 5d. Set up 2-D grid/block dimensions for matmul kernels
    //
    // For a 2-D kernel launch, we use dim3 to specify (x, y) dimensions.
    // Each thread handles one element of the output matrix.
    // -----------------------------------------------------------------------
    // Tile size for 2D kernels: 16x16 = 256 threads per block (a common choice)
    dim3 block2d(16, 16);

    // Helper lambda to compute 2D grid dimensions for a (rows x cols) output
    // grid_x covers columns, grid_y covers rows
    auto make_grid2d = [](int rows, int cols) {
        return dim3(CEIL_DIV(cols, 16), CEIL_DIV(rows, 16));
    };

    // ========================================================================
    // 5e. TRAINING LOOP
    // ========================================================================
    printf("Starting training...\n");
    printf("%-6s %-8s %-10s\n", "Epoch", "Loss", "Train Acc");
    printf("-------------------------------\n");

    int num_batches = n_train / B;

    for (int epoch = 0; epoch < NUM_EPOCHS; epoch++) {
        float total_loss = 0.0f;
        int   correct    = 0;

        for (int batch = 0; batch < num_batches; batch++) {
            int offset = batch * B;  // starting index into training data

            // ------------------------------------------------------------------
            // FORWARD PASS
            // ------------------------------------------------------------------

            // Copy this batch's data from CPU to GPU
            cudaCheck(cudaMemcpy(d_inp,
                h_train_images + offset * INPUT_SIZE,
                B * INPUT_SIZE * sizeof(float),
                cudaMemcpyHostToDevice));
            cudaCheck(cudaMemcpy(d_labels,
                h_train_labels + offset,
                B * sizeof(int),
                cudaMemcpyHostToDevice));

            // Layer 1: Linear(784 -> 256)
            //   h1_pre = inp * W1^T + b1
            matmul_forward<<<make_grid2d(B, HIDDEN1_SIZE), block2d>>>(
                d_inp, d_W1, d_b1, d_h1_pre, B, INPUT_SIZE, HIDDEN1_SIZE);
            // Copy h1_pre -> h1, then apply ReLU in-place on h1
            cudaCheck(cudaMemcpy(d_h1, d_h1_pre,
                B * HIDDEN1_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
            relu_forward<<<CEIL_DIV(B * HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_h1, B * HIDDEN1_SIZE);

            // Layer 2: Linear(256 -> 128)
            matmul_forward<<<make_grid2d(B, HIDDEN2_SIZE), block2d>>>(
                d_h1, d_W2, d_b2, d_h2_pre, B, HIDDEN1_SIZE, HIDDEN2_SIZE);
            cudaCheck(cudaMemcpy(d_h2, d_h2_pre,
                B * HIDDEN2_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
            relu_forward<<<CEIL_DIV(B * HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_h2, B * HIDDEN2_SIZE);

            // Layer 3: Linear(128 -> 64)
            matmul_forward<<<make_grid2d(B, HIDDEN3_SIZE), block2d>>>(
                d_h2, d_W3, d_b3, d_h3_pre, B, HIDDEN2_SIZE, HIDDEN3_SIZE);
            cudaCheck(cudaMemcpy(d_h3, d_h3_pre,
                B * HIDDEN3_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
            relu_forward<<<CEIL_DIV(B * HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_h3, B * HIDDEN3_SIZE);

            // Layer 4: Linear(64 -> 10) - NO ReLU here, just raw logits
            matmul_forward<<<make_grid2d(B, OUTPUT_SIZE), block2d>>>(
                d_h3, d_W4, d_b4, d_logits, B, HIDDEN3_SIZE, OUTPUT_SIZE);

            // Softmax: turn logits into probabilities
            // One CUDA block per sample, BLOCK_SIZE threads per block
            softmax_forward<<<B, BLOCK_SIZE>>>(d_probs, d_logits, B, OUTPUT_SIZE);

            // Compute cross-entropy loss and gradient of logits
            // Reset losses to 0 before accumulating
            cudaCheck(cudaMemset(d_losses, 0, B * sizeof(float)));
            cross_entropy_loss_and_grad<<<B, BLOCK_SIZE>>>(
                d_probs, d_labels, d_losses, d_dlogits, B, OUTPUT_SIZE);

            // Read losses back to CPU to accumulate statistics
            cudaCheck(cudaMemcpy(h_losses, d_losses,
                B * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < B; i++) total_loss += h_losses[i];

            // ------------------------------------------------------------------
            // BACKWARD PASS  (reverse order through the layers)
            // ------------------------------------------------------------------
            // At this point d_dlogits already holds the gradient of the loss
            // w.r.t. the logits (computed inside cross_entropy_loss_and_grad).

            // --- Layer 4 backward ---
            // dW4, db4
            matmul_backward_weight<<<make_grid2d(OUTPUT_SIZE, HIDDEN3_SIZE), block2d>>>(
                d_dW4, d_dlogits, d_h3, B, HIDDEN3_SIZE, OUTPUT_SIZE);
            matmul_backward_bias<<<CEIL_DIV(OUTPUT_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_db4, d_dlogits, B, OUTPUT_SIZE);
            // d_dh3: gradient w.r.t h3 (input to layer 4)
            matmul_backward_input<<<make_grid2d(B, HIDDEN3_SIZE), block2d>>>(
                d_dh3, d_dlogits, d_W4, B, HIDDEN3_SIZE, OUTPUT_SIZE);

            // ReLU backward for layer 3:
            //   d_dh3_pre[i] = d_dh3[i]  if h3_pre[i] > 0, else 0
            relu_backward<<<CEIL_DIV(B * HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_dh3_pre, d_dh3, d_h3_pre, B * HIDDEN3_SIZE);

            // --- Layer 3 backward ---
            matmul_backward_weight<<<make_grid2d(HIDDEN3_SIZE, HIDDEN2_SIZE), block2d>>>(
                d_dW3, d_dh3_pre, d_h2, B, HIDDEN2_SIZE, HIDDEN3_SIZE);
            matmul_backward_bias<<<CEIL_DIV(HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_db3, d_dh3_pre, B, HIDDEN3_SIZE);
            matmul_backward_input<<<make_grid2d(B, HIDDEN2_SIZE), block2d>>>(
                d_dh2, d_dh3_pre, d_W3, B, HIDDEN2_SIZE, HIDDEN3_SIZE);

            // ReLU backward for layer 2
            relu_backward<<<CEIL_DIV(B * HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_dh2_pre, d_dh2, d_h2_pre, B * HIDDEN2_SIZE);

            // --- Layer 2 backward ---
            matmul_backward_weight<<<make_grid2d(HIDDEN2_SIZE, HIDDEN1_SIZE), block2d>>>(
                d_dW2, d_dh2_pre, d_h1, B, HIDDEN1_SIZE, HIDDEN2_SIZE);
            matmul_backward_bias<<<CEIL_DIV(HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_db2, d_dh2_pre, B, HIDDEN2_SIZE);
            matmul_backward_input<<<make_grid2d(B, HIDDEN1_SIZE), block2d>>>(
                d_dh1, d_dh2_pre, d_W2, B, HIDDEN1_SIZE, HIDDEN2_SIZE);

            // ReLU backward for layer 1
            relu_backward<<<CEIL_DIV(B * HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_dh1_pre, d_dh1, d_h1_pre, B * HIDDEN1_SIZE);

            // --- Layer 1 backward ---
            matmul_backward_weight<<<make_grid2d(HIDDEN1_SIZE, INPUT_SIZE), block2d>>>(
                d_dW1, d_dh1_pre, d_inp, B, INPUT_SIZE, HIDDEN1_SIZE);
            matmul_backward_bias<<<CEIL_DIV(HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_db1, d_dh1_pre, B, HIDDEN1_SIZE);
            // (no need to backprop into d_inp - it's the raw input pixel data)

            // ------------------------------------------------------------------
            // OPTIMIZER STEP: SGD with momentum
            // ------------------------------------------------------------------
            // Update all parameters using their computed gradients

            // Layer 1
            sgd_update<<<CEIL_DIV(W1_size, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_W1, d_vW1, d_dW1, LEARNING_RATE, MOMENTUM, W1_size);
            sgd_update<<<CEIL_DIV(HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_b1, d_vb1, d_db1, LEARNING_RATE, MOMENTUM, HIDDEN1_SIZE);
            // Layer 2
            sgd_update<<<CEIL_DIV(W2_size, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_W2, d_vW2, d_dW2, LEARNING_RATE, MOMENTUM, W2_size);
            sgd_update<<<CEIL_DIV(HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_b2, d_vb2, d_db2, LEARNING_RATE, MOMENTUM, HIDDEN2_SIZE);
            // Layer 3
            sgd_update<<<CEIL_DIV(W3_size, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_W3, d_vW3, d_dW3, LEARNING_RATE, MOMENTUM, W3_size);
            sgd_update<<<CEIL_DIV(HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_b3, d_vb3, d_db3, LEARNING_RATE, MOMENTUM, HIDDEN3_SIZE);
            // Layer 4
            sgd_update<<<CEIL_DIV(W4_size, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_W4, d_vW4, d_dW4, LEARNING_RATE, MOMENTUM, W4_size);
            sgd_update<<<CEIL_DIV(OUTPUT_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
                d_b4, d_vb4, d_db4, LEARNING_RATE, MOMENTUM, OUTPUT_SIZE);

            // ------------------------------------------------------------------
            // Count correct predictions for training accuracy
            // (bring probabilities back to CPU for argmax)
            // ------------------------------------------------------------------
            float* h_probs = (float*)malloc(B * OUTPUT_SIZE * sizeof(float));
            cudaCheck(cudaMemcpy(h_probs, d_probs,
                B * OUTPUT_SIZE * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < B; i++) {
                int pred = 0;
                for (int c = 1; c < OUTPUT_SIZE; c++) {
                    if (h_probs[i * OUTPUT_SIZE + c] > h_probs[i * OUTPUT_SIZE + pred])
                        pred = c;
                }
                if (pred == h_train_labels[offset + i]) correct++;
            }
            free(h_probs);
        }

        float avg_loss = total_loss / (float)(num_batches * B);
        float train_acc = 100.0f * correct / (float)(num_batches * B);
        printf("%-6d %-8.4f %-10.2f%%\n", epoch + 1, avg_loss, train_acc);
    }

    // ========================================================================
    // 5f. EVALUATION on Test Set
    // ========================================================================
    printf("\n--- Test Set Evaluation ---\n");

    // Copy final weights back to CPU for evaluation
    // (we run the test set batch by batch as well)
    int test_batches = n_test / B;
    int test_correct = 0;

    for (int batch = 0; batch < test_batches; batch++) {
        int offset = batch * B;

        cudaCheck(cudaMemcpy(d_inp,
            h_test_images + offset * INPUT_SIZE,
            B * INPUT_SIZE * sizeof(float),
            cudaMemcpyHostToDevice));

        // Forward pass only (no gradients needed at test time)
        matmul_forward<<<make_grid2d(B, HIDDEN1_SIZE), block2d>>>(
            d_inp, d_W1, d_b1, d_h1_pre, B, INPUT_SIZE, HIDDEN1_SIZE);
        cudaCheck(cudaMemcpy(d_h1, d_h1_pre,
            B * HIDDEN1_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
        relu_forward<<<CEIL_DIV(B * HIDDEN1_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
            d_h1, B * HIDDEN1_SIZE);

        matmul_forward<<<make_grid2d(B, HIDDEN2_SIZE), block2d>>>(
            d_h1, d_W2, d_b2, d_h2_pre, B, HIDDEN1_SIZE, HIDDEN2_SIZE);
        cudaCheck(cudaMemcpy(d_h2, d_h2_pre,
            B * HIDDEN2_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
        relu_forward<<<CEIL_DIV(B * HIDDEN2_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
            d_h2, B * HIDDEN2_SIZE);

        matmul_forward<<<make_grid2d(B, HIDDEN3_SIZE), block2d>>>(
            d_h2, d_W3, d_b3, d_h3_pre, B, HIDDEN2_SIZE, HIDDEN3_SIZE);
        cudaCheck(cudaMemcpy(d_h3, d_h3_pre,
            B * HIDDEN3_SIZE * sizeof(float), cudaMemcpyDeviceToDevice));
        relu_forward<<<CEIL_DIV(B * HIDDEN3_SIZE, BLOCK_SIZE), BLOCK_SIZE>>>(
            d_h3, B * HIDDEN3_SIZE);

        matmul_forward<<<make_grid2d(B, OUTPUT_SIZE), block2d>>>(
            d_h3, d_W4, d_b4, d_logits, B, HIDDEN3_SIZE, OUTPUT_SIZE);
        softmax_forward<<<B, BLOCK_SIZE>>>(d_probs, d_logits, B, OUTPUT_SIZE);

        // Argmax on CPU
        float* h_probs = (float*)malloc(B * OUTPUT_SIZE * sizeof(float));
        cudaCheck(cudaMemcpy(h_probs, d_probs,
            B * OUTPUT_SIZE * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < B; i++) {
            int pred = 0;
            for (int c = 1; c < OUTPUT_SIZE; c++) {
                if (h_probs[i * OUTPUT_SIZE + c] > h_probs[i * OUTPUT_SIZE + pred])
                    pred = c;
            }
            if (pred == h_test_labels[offset + i]) test_correct++;
        }
        free(h_probs);
    }

    float test_acc = 100.0f * test_correct / (float)(test_batches * B);
    printf("Test Accuracy: %.2f%%\n", test_acc);

    // ========================================================================
    // 5g. CLEANUP - Free all GPU and CPU memory
    // ========================================================================
    // GPU
    cudaFree(d_W1); cudaFree(d_b1); cudaFree(d_vW1); cudaFree(d_vb1);
    cudaFree(d_W2); cudaFree(d_b2); cudaFree(d_vW2); cudaFree(d_vb2);
    cudaFree(d_W3); cudaFree(d_b3); cudaFree(d_vW3); cudaFree(d_vb3);
    cudaFree(d_W4); cudaFree(d_b4); cudaFree(d_vW4); cudaFree(d_vb4);
    cudaFree(d_dW1); cudaFree(d_db1); cudaFree(d_dW2); cudaFree(d_db2);
    cudaFree(d_dW3); cudaFree(d_db3); cudaFree(d_dW4); cudaFree(d_db4);
    cudaFree(d_inp); cudaFree(d_h1_pre); cudaFree(d_h1);
    cudaFree(d_h2_pre); cudaFree(d_h2);
    cudaFree(d_h3_pre); cudaFree(d_h3);
    cudaFree(d_logits); cudaFree(d_probs);
    cudaFree(d_dlogits); cudaFree(d_dh1); cudaFree(d_dh1_pre);
    cudaFree(d_dh2); cudaFree(d_dh2_pre); cudaFree(d_dh3); cudaFree(d_dh3_pre);
    cudaFree(d_labels); cudaFree(d_losses);

    // CPU
    free(h_W1); free(h_b1); free(h_W2); free(h_b2);
    free(h_W3); free(h_b3); free(h_W4); free(h_b4);
    free(h_train_images); free(h_train_labels);
    free(h_test_images);  free(h_test_labels);
    free(h_losses);

    printf("\nDone.\n");
    return 0;
}
