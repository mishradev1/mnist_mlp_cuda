/*
 * mnist_loader.h
 *
 * Loads the MNIST dataset from the standard binary IDX file format.
 * After running download_mnist.py, you will have:
 *   - train-images.idx3-ubyte  (60000 images, 28x28 pixels each)
 *   - train-labels.idx1-ubyte  (60000 labels, 0-9)
 *   - t10k-images.idx3-ubyte   (10000 test images)
 *   - t10k-labels.idx1-ubyte   (10000 test labels)
 *
 * The IDX file format stores numbers in big-endian byte order,
 * so we need to swap bytes when reading on a little-endian x86 CPU.
 */

#ifndef MNIST_LOADER_H
#define MNIST_LOADER_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

// -------------------------------------------------------------------------
// Helper: Swap 4 bytes from big-endian to little-endian
// MNIST files are written in big-endian format (network byte order).
// On x86 (which is little-endian), we need to reverse the bytes.
// -------------------------------------------------------------------------
static uint32_t swap_endian(uint32_t val) {
    return ((val & 0xFF000000) >> 24) |
           ((val & 0x00FF0000) >>  8) |
           ((val & 0x0000FF00) <<  8) |
           ((val & 0x000000FF) << 24);
}

// -------------------------------------------------------------------------
// Load MNIST images from an IDX3 file.
//
// Parameters:
//   filepath  - path to the .idx3-ubyte file
//   num_images - output: how many images were loaded
//   img_size   - output: number of pixels per image (should be 784 = 28*28)
//
// Returns: float array of shape [num_images * img_size], values in [0, 1].
//          Caller is responsible for free()-ing this memory.
// -------------------------------------------------------------------------
float* load_mnist_images(const char* filepath, int* num_images, int* img_size) {
    FILE* fp = fopen(filepath, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: could not open file: %s\n", filepath);
        fprintf(stderr, "       Did you run `python download_mnist.py` first?\n");
        exit(1);
    }

    // Read header fields (each is a 4-byte big-endian integer)
    uint32_t magic, n_images, n_rows, n_cols;
    fread(&magic,    sizeof(uint32_t), 1, fp);
    fread(&n_images, sizeof(uint32_t), 1, fp);
    fread(&n_rows,   sizeof(uint32_t), 1, fp);
    fread(&n_cols,   sizeof(uint32_t), 1, fp);

    // Convert from big-endian to little-endian
    magic    = swap_endian(magic);
    n_images = swap_endian(n_images);
    n_rows   = swap_endian(n_rows);
    n_cols   = swap_endian(n_cols);

    // Magic number for image files is 0x00000803
    if (magic != 0x00000803) {
        fprintf(stderr, "ERROR: bad magic number in image file: %u\n", magic);
        exit(1);
    }

    int pixels_per_image = (int)(n_rows * n_cols); // 784
    *num_images = (int)n_images;
    *img_size   = pixels_per_image;

    // Allocate output array
    float* images = (float*)malloc(n_images * pixels_per_image * sizeof(float));
    if (!images) { fprintf(stderr, "ERROR: malloc failed for images\n"); exit(1); }

    // Read raw bytes (each pixel is 1 byte, 0-255) and normalize to [0, 1]
    uint8_t* raw = (uint8_t*)malloc(n_images * pixels_per_image);
    fread(raw, 1, n_images * pixels_per_image, fp);
    for (uint32_t i = 0; i < n_images * pixels_per_image; i++) {
        images[i] = raw[i] / 255.0f;
    }
    free(raw);
    fclose(fp);

    printf("Loaded %u images (%u x %u = %d pixels each) from %s\n",
           n_images, n_rows, n_cols, pixels_per_image, filepath);
    return images;
}

// -------------------------------------------------------------------------
// Load MNIST labels from an IDX1 file.
//
// Returns: int array of shape [num_labels], values 0-9.
//          Caller is responsible for free()-ing this memory.
// -------------------------------------------------------------------------
int* load_mnist_labels(const char* filepath, int* num_labels) {
    FILE* fp = fopen(filepath, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: could not open file: %s\n", filepath);
        exit(1);
    }

    uint32_t magic, n_labels;
    fread(&magic,    sizeof(uint32_t), 1, fp);
    fread(&n_labels, sizeof(uint32_t), 1, fp);
    magic    = swap_endian(magic);
    n_labels = swap_endian(n_labels);

    // Magic number for label files is 0x00000801
    if (magic != 0x00000801) {
        fprintf(stderr, "ERROR: bad magic number in label file: %u\n", magic);
        exit(1);
    }

    *num_labels = (int)n_labels;
    int* labels = (int*)malloc(n_labels * sizeof(int));
    if (!labels) { fprintf(stderr, "ERROR: malloc failed for labels\n"); exit(1); }

    uint8_t* raw = (uint8_t*)malloc(n_labels);
    fread(raw, 1, n_labels, fp);
    for (uint32_t i = 0; i < n_labels; i++) {
        labels[i] = (int)raw[i];
    }
    free(raw);
    fclose(fp);

    printf("Loaded %u labels from %s\n", n_labels, filepath);
    return labels;
}

#endif // MNIST_LOADER_H
