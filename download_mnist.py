"""
download_mnist.py

Downloads the MNIST dataset from Yann LeCun's website and saves the
raw IDX binary files. These binary files are then read directly by
our C/CUDA code in mnist_loader.h.

Usage:
    python download_mnist.py
"""

import urllib.request
import gzip
import os
import shutil

# Official MNIST mirror (LeCun's site)
BASE_URL = "http://yann.lecun.com/exdb/mnist/"

# All 4 MNIST files
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

# After decompressing, these are the names our C code expects
# (renamed to match what mnist_loader.h opens)
OUTPUT_NAMES = [
    "train-images.idx3-ubyte",
    "train-labels.idx1-ubyte",
    "t10k-images.idx3-ubyte",
    "t10k-labels.idx1-ubyte",
]

def download_and_extract():
    for gz_name, out_name in zip(FILES, OUTPUT_NAMES):
        if os.path.exists(out_name):
            print(f"  Already exists: {out_name}")
            continue

        url = BASE_URL + gz_name
        print(f"Downloading {url} ...")
        try:
            urllib.request.urlretrieve(url, gz_name)
        except Exception:
            # Fallback mirror if LeCun's site is down
            alt_url = f"https://storage.googleapis.com/cvdf-datasets/mnist/{gz_name}"
            print(f"  Primary failed, trying: {alt_url}")
            urllib.request.urlretrieve(alt_url, gz_name)

        print(f"  Extracting -> {out_name}")
        with gzip.open(gz_name, 'rb') as f_in, open(out_name, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)

        os.remove(gz_name)  # Remove the .gz file after extraction
        print(f"  Done: {out_name}")

    print("\nAll MNIST files ready!")
    print("You can now run: make && ./mlp")

if __name__ == "__main__":
    download_and_extract()
