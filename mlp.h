/*
 * mlp.h  -  MLP model struct and high-level operations.
 *
 * Provides a clean API over the raw CUDA kernels:
 *
 *   mlp_alloc()    - allocate and initialize all GPU/CPU buffers
 *   mlp_free()     - release every buffer
 *   mlp_forward()  - run a full forward pass for one batch
 *   mlp_backward() - compute all gradients for the current batch
 *   mlp_update()   - apply SGD-with-momentum to all parameters
 *   mlp_evaluate() - forward-only pass, returns number of correct predictions
 *
 * Architecture:
 *   Input(784) -> Linear(784->256) -> ReLU
 *              -> Linear(256->128) -> ReLU
 *              -> Linear(128->64)  -> ReLU
 *              -> Linear(64->10)   -> Softmax
 *
 * Loss:      Cross-Entropy
 * Optimizer: SGD with momentum
 */

#ifndef MLP_H
#define MLP_H

#include "common.h"

// ============================================================================
// MLP - bundles all GPU (and a few CPU) buffers that describe the network.
// ============================================================================
typedef struct {
    // ---- Parameters (device) ----
    float *d_W1, *d_b1;   // Layer 1  [HIDDEN1_SIZE x INPUT_SIZE],   [HIDDEN1_SIZE]
    float *d_W2, *d_b2;   // Layer 2  [HIDDEN2_SIZE x HIDDEN1_SIZE], [HIDDEN2_SIZE]
    float *d_W3, *d_b3;   // Layer 3  [HIDDEN3_SIZE x HIDDEN2_SIZE], [HIDDEN3_SIZE]
    float *d_W4, *d_b4;   // Layer 4  [OUTPUT_SIZE  x HIDDEN3_SIZE], [OUTPUT_SIZE]

    // ---- Momentum velocity buffers (device, zeroed on alloc) ----
    float *d_vW1, *d_vb1;
    float *d_vW2, *d_vb2;
    float *d_vW3, *d_vb3;
    float *d_vW4, *d_vb4;

    // ---- Forward-pass activation cache (device) ----
    // We keep pre-ReLU values so the backward pass can compute ReLU gradients.
    float *d_inp;               // current batch input      [B x INPUT_SIZE]
    float *d_h1_pre, *d_h1;    // layer 1: before/after ReLU [B x HIDDEN1_SIZE]
    float *d_h2_pre, *d_h2;    // layer 2
    float *d_h3_pre, *d_h3;    // layer 3
    float *d_logits;            // layer 4 output (raw logits) [B x OUTPUT_SIZE]
    float *d_probs;             // softmax probabilities        [B x OUTPUT_SIZE]

    // ---- Labels & per-sample losses (device) ----
    int   *d_labels;
    float *d_losses;

    // ---- Gradient buffers (device) ----
    float *d_dlogits;
    float *d_dh3, *d_dh3_pre;
    float *d_dh2, *d_dh2_pre;
    float *d_dh1, *d_dh1_pre;

    float *d_dW1, *d_db1;
    float *d_dW2, *d_db2;
    float *d_dW3, *d_db3;
    float *d_dW4, *d_db4;

    // ---- Sizes (cached for convenience) ----
    int W1_size, W2_size, W3_size, W4_size;
    int B;  // batch size
} MLP;

// ============================================================================
// mlp_alloc
//
// Allocates and initializes all GPU and CPU buffers.
// Weights are Xavier-initialized; velocities and biases are zeroed.
// Returns a heap-allocated MLP struct (caller must call mlp_free).
// ============================================================================
MLP* mlp_alloc(int batch_size);

// ============================================================================
// mlp_free
//
// Frees all GPU buffers owned by the MLP, then frees the struct itself.
// ============================================================================
void mlp_free(MLP* net);

// ============================================================================
// mlp_forward
//
// Runs a full forward pass for one mini-batch.
//
//   h_images  - host pointer to image data, offset to the current batch start
//   h_labels  - host pointer to label data, offset to the current batch start
//
// After this call:
//   net->d_probs   holds softmax probabilities for the batch
//   net->d_losses  holds per-sample cross-entropy loss
//   net->d_dlogits holds the gradient of the loss w.r.t. logits
//
// Returns the average cross-entropy loss over the batch.
// ============================================================================
float mlp_forward(MLP* net, const float* h_images, const int* h_labels);

// ============================================================================
// mlp_backward
//
// Computes all parameter gradients for the current batch.
// Must be called AFTER mlp_forward (uses cached activations).
// ============================================================================
void mlp_backward(MLP* net);

// ============================================================================
// mlp_update
//
// Applies one SGD-with-momentum step to all parameters using the
// gradients computed by mlp_backward.
// ============================================================================
void mlp_update(MLP* net, float lr, float momentum);

// ============================================================================
// mlp_evaluate
//
// Forward-only pass over one mini-batch from the host arrays.
// Returns the number of correctly classified samples in this batch.
// (No gradient computation, no parameter update.)
// ============================================================================
int mlp_evaluate(MLP* net, const float* h_images, const int* h_labels);

#endif // MLP_H
