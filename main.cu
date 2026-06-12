/*
 * main.cu  -  Entry point: load data, train, evaluate.
 *
 * This file is intentionally kept thin. It only handles:
 *   1. Loading the MNIST dataset (via mnist_loader.h)
 *   2. Creating the MLP (via mlp.h / mlp.cu)
 *   3. The training loop (forward + backward + update)
 *   4. Test-set evaluation
 *   5. Cleanup
 *
 * All GPU kernels and MLP internals live in mlp.cu.
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "common.h"
#include "mnist_loader.h"
#include "mlp.h"

int main(void) {
    srand(42);  // fix random seed for reproducibility

    // -------------------------------------------------------------------------
    // 1. Load MNIST dataset
    // -------------------------------------------------------------------------
    int n_train, n_test, img_size_train, img_size_test, n_train_labels, n_test_labels;

    float* h_train_images = load_mnist_images(
        "train-images.idx3-ubyte", &n_train, &img_size_train);
    int*   h_train_labels = load_mnist_labels(
        "train-labels.idx1-ubyte", &n_train_labels);
    float* h_test_images  = load_mnist_images(
        "t10k-images.idx3-ubyte",  &n_test,  &img_size_test);
    int*   h_test_labels  = load_mnist_labels(
        "t10k-labels.idx1-ubyte",  &n_test_labels);

    printf("\nDataset: %d training, %d test samples. Image size: %d\n\n",
           n_train, n_test, INPUT_SIZE);

    // -------------------------------------------------------------------------
    // 2. Build the MLP (allocates and initializes all GPU buffers)
    // -------------------------------------------------------------------------
    MLP* net = mlp_alloc(BATCH_SIZE);

    // -------------------------------------------------------------------------
    // 3. Training loop
    // -------------------------------------------------------------------------
    printf("Starting training...\n");
    printf("%-6s %-8s %-10s\n", "Epoch", "Loss", "Train Acc");
    printf("-------------------------------\n");

    int num_batches = n_train / BATCH_SIZE;

    for (int epoch = 0; epoch < NUM_EPOCHS; epoch++) {
        float total_loss = 0.0f;
        int   correct    = 0;

        for (int batch = 0; batch < num_batches; batch++) {
            int offset = batch * BATCH_SIZE;

            // Forward pass: returns average loss for this batch
            float batch_loss = mlp_forward(
                net,
                h_train_images + offset * INPUT_SIZE,
                h_train_labels + offset);
            total_loss += batch_loss * BATCH_SIZE;  // accumulate raw sum

            // Backward pass: compute all gradients
            mlp_backward(net);

            // Optimizer step: update weights with SGD + momentum
            mlp_update(net, LEARNING_RATE, MOMENTUM);

            // Count correct predictions for training accuracy
            correct += mlp_evaluate(
                net,
                h_train_images + offset * INPUT_SIZE,
                h_train_labels + offset);
        }

        float avg_loss  = total_loss / (float)(num_batches * BATCH_SIZE);
        float train_acc = 100.0f * correct / (float)(num_batches * BATCH_SIZE);
        printf("%-6d %-8.4f %-10.2f%%\n", epoch + 1, avg_loss, train_acc);
    }

    // -------------------------------------------------------------------------
    // 4. Test-set evaluation
    // -------------------------------------------------------------------------
    printf("\n--- Test Set Evaluation ---\n");

    int test_batches = n_test / BATCH_SIZE;
    int test_correct = 0;

    for (int batch = 0; batch < test_batches; batch++) {
        int offset = batch * BATCH_SIZE;
        test_correct += mlp_evaluate(
            net,
            h_test_images + offset * INPUT_SIZE,
            h_test_labels + offset);
    }

    float test_acc = 100.0f * test_correct / (float)(test_batches * BATCH_SIZE);
    printf("Test Accuracy: %.2f%%\n", test_acc);

    // -------------------------------------------------------------------------
    // 5. Cleanup
    // -------------------------------------------------------------------------
    mlp_free(net);

    free(h_train_images); free(h_train_labels);
    free(h_test_images);  free(h_test_labels);

    printf("\nDone.\n");
    return 0;
}
