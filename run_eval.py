"""Rebuild the course E1 table from full feature caches on CPU."""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import cv2
import numpy as np


def search(gallery, query, data, zero_ids=()):
    if (gallery.ndim != 2 or query.shape != (len(data["gnd"]), gallery.shape[1])
            or gallery.shape[0] != len(data["imlist"]) or gallery.dtype != np.float32
            or query.dtype != np.float32):
        raise ValueError("Feature arrays do not match the benchmark.")
    start = perf_counter()
    scores = gallery @ query.T
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite similarity scores.")
    if len(zero_ids):
        scores[zero_ids, :] = -np.inf
    ranks = np.argsort(-scores, axis=0, kind="stable")
    return ranks, (perf_counter() - start) * 1000 / len(query)


def rerank(ransac, sift, data, ranks):
    cv2.setRNGSeed(42)
    cv2.setNumThreads(4)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    updated = ranks.copy()
    start = perf_counter()
    for qi, name in enumerate(data["qimlist"]):
        query = ransac.features(sift / "query", qi, name)
        candidates = ranks[:ransac.TOP_N, qi]
        votes = []
        for idx in candidates:
            gallery = ransac.features(sift / "gallery", idx, data["imlist"][idx])
            votes.append(ransac.verify(cv2, matcher, query, gallery))
        updated[:len(candidates), qi] = candidates[np.argsort(-np.asarray(votes), kind="stable")]
        if (qi + 1) % 10 == 0:
            print(f"  RANSAC {qi + 1}/{len(data['qimlist'])}", flush=True)
    return updated, (perf_counter() - start) * 1000 / len(data["qimlist"])


def evaluate(project):
    sys.path.insert(0, str(project))
    sys.path.insert(0, str(project / "third_party" / "revisitop" / "python"))
    import baseline
    import run_ransac
    from evaluate import compute_map

    cache = project / "cache"
    for dataset in ("roxford5k", "rparis6k"):
        print(dataset, flush=True)
        data, _, digest = baseline.read_data(dataset)

        def row(method, dimension, order, search_ms, geometry_ms=0.0):
            values = dict(dataset=dataset, method=method, dimension=dimension,
                          global_bytes_per_image=4 * dimension)
            for label in ("Medium", "Hard"):
                gt = baseline.protocol(data["gnd"], label == "Hard")
                ap, _, precision, _ = compute_map(order, gt, [10])
                values[f"{label}_mAP_pct"] = round(100 * ap, 6)
                values[f"{label}_mP_at_10_pct"] = round(100 * precision[0], 6)
            values.update(search_ms=round(search_ms, 6), rerank_ms=round(geometry_ms, 6),
                          total_ms_per_query=round(search_ms + geometry_ms, 6))
            print(f"  {method}: M {values['Medium_mAP_pct']:.2f}, H {values['Hard_mAP_pct']:.2f}", flush=True)
            return values

        for tag, method in (("dinos14_518_cls", "DINOv2-S/14 518 CLS"),
                            ("openclip_b32", "OpenCLIP-B/32")):
            path = cache / f"{dataset}_{tag}_full.npz"
            with np.load(path, allow_pickle=False) as stored:
                annotation = (json.loads(stored["meta"].item())["annotation"]
                              if "meta" in stored else stored["annotation"].item())
                if annotation != digest or not np.array_equal(stored["ids"], np.arange(len(data["imlist"]))):
                    raise ValueError(f"Annotation or gallery order mismatch: {path}")
                gallery, query = stored["gallery"], stored["query"]
            ranks, search_ms = search(gallery, query, data)
            yield row(method, gallery.shape[1], ranks, search_ms)

        sift = cache / "sift" / dataset
        summary = json.loads((sift / "summary.json").read_text(encoding="utf-8"))
        if summary["annotation_sha256"] != digest:
            raise ValueError(f"SIFT annotation mismatch: {sift}")
        for k in (64, 256):
            folder = cache / "vlad" / dataset / f"k{k}"
            gallery = np.load(folder / "gallery.npy", mmap_mode="r")
            query = np.load(folder / "query.npy", mmap_mode="r")
            if gallery.shape[1] != k * 128 or not np.all(query.any(axis=1)):
                raise ValueError(f"Invalid VLAD vectors: {folder}")
            zero_ids = np.flatnonzero(~gallery.any(axis=1))
            ranks, search_ms = search(gallery, query, data, zero_ids)
            yield row(f"VLAD K={k}", gallery.shape[1], ranks, search_ms)
            updated, geometry_ms = rerank(run_ransac, sift, data, ranks)
            yield row(f"VLAD K={k} + RANSAC Top-{run_ransac.TOP_N}", gallery.shape[1],
                      updated, search_ms, geometry_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, help="Default: results/E1_main.csv under the project")
    args = parser.parse_args()
    project = args.project.resolve()
    output = args.output or project / "results" / "E1_main.csv"
    rows = list(evaluate(project))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, mode="w", newline="",
                                     encoding="utf-8-sig", suffix=".tmp") as stream:
        temp = Path(stream.name)
    try:
        with temp.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {len(rows)} rows: {output}", flush=True)


if __name__ == "__main__":
    main()
