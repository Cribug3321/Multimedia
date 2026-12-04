"""Encode cached SIFT into VLAD and score one full Revisited benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

# Small per-image matrix products perform well with a modest BLAS thread count.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np


ROOT = Path(__file__).resolve().parent


def encode(desc, centers, bias):
    vector = np.zeros_like(centers)
    if len(desc):
        x = desc.astype(np.float32)
        labels = np.argmax(x @ centers.T - bias, axis=1)
        np.add.at(vector, labels, x - centers[labels])
        norms = np.linalg.norm(vector, axis=1, keepdims=True)
        np.divide(vector, norms, out=vector, where=norms > 0)
        length = np.linalg.norm(vector)
        if length:
            vector /= length
    return vector.ravel()


def encode_split(folder, names, centers, dest):
    vectors = np.lib.format.open_memmap(dest, mode="w+", dtype=np.float32,
                                        shape=(len(names), centers.size))
    bias = np.square(centers).sum(axis=1) / 2
    empty = []
    count = 0
    for idx, name in enumerate(names):
        path = folder / f"{idx:05d}.npz"
        with np.load(path, allow_pickle=False) as f:
            desc = f["descriptors"]
            if f["name"].item() != str(name) or desc.ndim != 2 or desc.shape[1] != 128 or desc.dtype != np.uint8:
                raise ValueError(f"SIFT cache mismatch: {path}")
        vector = encode(desc, centers, bias)
        if not np.any(vector):
            empty.append(idx)
        vectors[idx] = vector
        count += len(desc)
        if (idx + 1) % 500 == 0 or idx + 1 == len(names):
            print(f"{folder.name} {idx + 1}/{len(names)}", flush=True)
    vectors.flush()
    del vectors
    return empty, count


def run(dataset, k):
    import baseline
    sys.path.insert(0, str(ROOT / "third_party" / "revisitop" / "python"))
    from evaluate import compute_map

    data, _, digest = baseline.read_data(dataset)
    sift = ROOT / "cache" / "sift" / dataset
    summary = json.loads((sift / "summary.json").read_text(encoding="utf-8"))
    if digest != summary["annotation_sha256"]:
        raise ValueError("SIFT cache and benchmark annotations disagree.")
    vocab = ROOT / "cache" / "vocab" / f"vlad_k{k}.npz"
    with np.load(vocab, allow_pickle=False) as f:
        centers = np.ascontiguousarray(f["centers"], dtype=np.float32)
    if centers.shape != (k, 128) or not np.isfinite(centers).all():
        raise ValueError(f"Invalid vocabulary: {vocab}")

    out = ROOT / "cache" / "vlad" / dataset / f"k{k}"
    out.mkdir(parents=True, exist_ok=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    key = f"{dataset}_vlad_k{k}"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        zeros = {}
        for split, names in (("gallery", data["imlist"]), ("query", data["qimlist"])):
            zeros[split], count = encode_split(sift / split, names, centers, work / f"{split}.npy")
            if count != summary[split]["descriptors"] or len(names) != summary[split]["images"]:
                raise ValueError(f"SIFT {split} counts disagree with summary.json")
        if zeros["query"]:
            raise ValueError(f"Cannot score empty query vectors: {zeros['query']}")
        gallery = np.load(work / "gallery.npy", mmap_mode="r")
        query = np.load(work / "query.npy", mmap_mode="r")
        start = time.perf_counter()
        scores = gallery @ query.T
        scores[zeros["gallery"], :] = -np.inf
        ranks = np.argsort(-scores, axis=0, kind="stable")
        search_ms = 1000 * (time.perf_counter() - start) / len(query)
        del gallery, query
        metrics = {}
        for label in ("Medium", "Hard"):
            gt = baseline.protocol(data["gnd"], label == "Hard")
            m, _, p, _ = compute_map(ranks, gt, [10])
            metrics[label] = {"mAP": float(100 * m), "mP@10": float(100 * p[0])}
        result = dict(dataset=dataset, k=k, dimension=centers.size,
                      normalization="intra-L2 then global L2", search="exact cosine, zero galleries last",
                      annotation_sha256=digest, vocab_sha256=hashlib.sha256(vocab.read_bytes()).hexdigest(),
                      gallery=len(data["imlist"]), queries=len(data["qimlist"]),
                      zero_vector_indices=zeros, batch_search_ms_per_query=search_ms,
                      metrics_percent=metrics)
        np.save(work / "ranks.npy", ranks.astype(np.int32))
        (work / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        for name in ("gallery.npy", "query.npy", "ranks.npy"):
            (work / name).replace(out / name)
        dest = results / f"{key}.json"
        (work / "metrics.json").replace(dest)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"VLAD evaluation complete: {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["roxford5k", "rparis6k"], required=True)
    parser.add_argument("--k", type=int, choices=[64, 256], required=True)
    args = parser.parse_args()
    run(args.dataset, args.k)
