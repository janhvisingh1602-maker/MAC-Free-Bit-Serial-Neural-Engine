"""MNIST IDX loading with checksum and format validation."""
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path
import numpy as np

BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}

def get_file(root, name):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if not path.exists():
        print("Downloading", name, flush=True)
        temp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(BASE + name, temp)
            if hashlib.md5(temp.read_bytes()).hexdigest() != FILES[name]:
                raise ValueError("Download checksum mismatch: " + name)
            temp.replace(path)
        finally:
            if temp.exists():
                temp.unlink()
    if hashlib.md5(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError("Invalid MNIST checksum. Remove and download again: " + str(path))
    return path

def load_idx(path, images):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    if images:
        magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
        if magic != 2051 or (rows, cols) != (28, 28) or len(raw) != 16 + n * 784:
            raise ValueError("Invalid MNIST image file")
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n, 784)
    magic, n = struct.unpack(">II", raw[:8])
    if magic != 2049 or len(raw) != 8 + n:
        raise ValueError("Invalid MNIST label file")
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8)
    if np.any(labels > 9):
        raise ValueError("Invalid MNIST class")
    return labels

def mnist(root, seed=42):
    paths = [get_file(root, n) for n in FILES]
    x, y, xt, yt = (load_idx(p, i % 2 == 0) for i, p in enumerate(paths))
    assert x.shape == (60000, 784) and y.shape == (60000,)
    assert xt.shape == (10000, 784) and yt.shape == (10000,)
    permutation = np.random.default_rng(seed).permutation(len(x))
    val, train = permutation[:5000], permutation[5000:]
    print("Dataset shape / checksum verification: PASS (55k train, 5k validation, 10k test)", flush=True)
    return (x[train].astype(np.float32)/255, y[train], x[val].astype(np.float32)/255,
            y[val], xt.astype(np.float32)/255, yt)

def smoke_data(seed):
    # Artificial 28x28 patterns, used ONLY to test pipeline plumbing offline.
    rng = np.random.default_rng(seed)
    proto = rng.uniform(0, 1, (10, 784)).astype(np.float32)
    def samples(n):
        y = np.arange(n) % 10
        rng.shuffle(y)
        x = np.clip(proto[y] + rng.normal(0, 0.1, (n, 784)), 0, 1).astype(np.float32)
        return x, y
    return (*samples(512), *samples(128), *samples(40))
