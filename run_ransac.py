"""Rerank the first 50 VLAD candidates using cached SIFT geometry."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
TOP_N = 50
RATIO = 0.75
PIXELS = 4.0
MIN_INLIERS = 8


def features(folder, index, expected_name):
    path = folder / f"{index:05d}.npz"
    with np.load(path, allow_pickle=False) as entry:
        desc, xy = entry["descriptors"], entry["xy"]
        if (entry["name"].item() != str(expected_name) or desc.shape != (len(xy), 128)
                or xy.shape != (len(desc), 2) or desc.dtype != np.uint8):
            raise ValueError(f"Inconsistent SIFT cache: {path}")
    return desc, xy


def verify(cv2, matcher, query, gallery):
    qdesc, qxy = query
    gdesc, gxy = gallery
    if min(len(qdesc), len(gdesc)) < MIN_INLIERS:
        return 0
    pairs = matcher.knnMatch(qdesc, gdesc, k=2)
    matches = [a for a, b in pairs if a.distance < RATIO * b.distance]
    # Retain the closest query match for each gallery descriptor.
    best = {}
    for m in matches:
        if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
            best[m.trainIdx] = m
    if len(best) < MIN_INLIERS:
        return 0
    src = np.float32([qxy[m.queryIdx] for m in best.values()])
    dst = np.float32([gxy[m.trainIdx] for m in best.values()])
    if min(len(np.unique(src, axis=0)), len(np.unique(dst, axis=0))) < 4:
        return 0
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, PIXELS,
                                       maxIters=2000, confidence=0.995)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return 0
    inliers = int(mask.sum())
    return inliers if inliers >= MIN_INLIERS else 0


def run(dataset, k):
    import cv2
    import baseline
    sys.path.insert(0, str(ROOT / "third_party" / "revisitop" / "python"))
    from evaluate import compute_map

    data, _, digest = baseline.read_data(dataset)
    cache = ROOT / "cache"
    sift = cache / "sift" / dataset
    results = ROOT / "results"
    key = f"{dataset}_vlad_k{k}"
    before = json.loads((results / f"{key}.json").read_text(encoding="utf-8"))
    summary = json.loads((sift / "summary.json").read_text(encoding="utf-8"))
    if digest != before["annotation_sha256"] or digest != summary["annotation_sha256"]:
        raise ValueError("Annotations differ from those used to produce the caches.")
    ranks = np.load(cache / "vlad" / dataset / f"k{k}" / "ranks.npy", allow_pickle=False)
    gallery_names, query_names = data["imlist"], data["qimlist"]
    if (ranks.shape != (len(gallery_names), len(query_names))
            or ranks.dtype.kind not in "iu"
            or not np.all(np.sort(ranks, axis=0) == np.arange(len(gallery_names))[:, None])):
        raise ValueError("Unexpected rank shape or invalid gallery indices.")

    def metrics(order):
        result = {}
        for label in ("Medium", "Hard"):
            m, _, p, _ = compute_map(order, baseline.protocol(data["gnd"], label == "Hard"), [10])
            result[label] = {"mAP": float(100 * m), "mP@10": float(100 * p[0])}
        return result

    original = metrics(ranks)
    for label, values in original.items():
        for metric, value in values.items():
            if not np.isclose(value, before["metrics_percent"][label][metric], rtol=0, atol=1e-6):
                raise ValueError("VLAD ranks and the baseline metrics disagree.")
    cv2.setRNGSeed(42)
    cv2.setNumThreads(4)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    reranked = ranks.copy()
    n = min(TOP_N, len(gallery_names))
    inliers = np.zeros((n, len(query_names)), dtype=np.int32)
    start = time.perf_counter()
    for qi, name in enumerate(query_names):
        query = features(sift / "query", qi, name)
        candidates = ranks[:n, qi]
        for pos, idx in enumerate(candidates):
            gallery = features(sift / "gallery", idx, gallery_names[idx])
            inliers[pos, qi] = verify(cv2, matcher, query, gallery)
        order = np.argsort(-inliers[:, qi], kind="stable")
        reranked[:n, qi] = candidates[order]
        print(f"query {qi + 1}/{len(query_names)}: {np.count_nonzero(inliers[:, qi])}/{n} verified", flush=True)
    elapsed = time.perf_counter() - start
    after = metrics(reranked)
    delta = {label: {m: after[label][m] - v for m, v in values.items()} for label, values in original.items()}
    result = dict(dataset=dataset, k=k, top_n=n, baseline_percent=original, metrics_percent=after,
                  delta_percentage_points=delta, annotation_sha256=digest, opencv=cv2.__version__,
                  ratio=RATIO, reprojection_pixels=PIXELS, min_inliers=MIN_INLIERS,
                  model="homography", max_iters=2000, confidence=0.995, seed=42,
                  mean_rerank_ms_per_query_including_cache_io=1000 * elapsed / len(query_names))
    name = f"{key}_ransac_top{n}"
    with tempfile.TemporaryDirectory(dir=results) as temp:
        folder = Path(temp)
        np.savez_compressed(folder / "ranks.npz", ranks=reranked, original_top=ranks[:n], inliers=inliers)
        (folder / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        (folder / "ranks.npz").replace(results / f"{name}_ranks.npz")
        (folder / "report.json").replace(results / f"{name}.json")
    print("After RANSAC (%):", json.dumps(after, indent=2))
    print("Change (percentage points):", json.dumps(delta, indent=2))
    print("RANSAC evaluation complete:", results / f"{name}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["roxford5k", "rparis6k"])
    parser.add_argument("--k", required=True, type=int, choices=[64, 256])
    args = parser.parse_args()
    run(args.dataset, args.k)
