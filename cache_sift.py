"""Cache SIFT descriptors and matching coordinates for the course retrieval project."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
import baseline

MAX_POINTS = 1000


def extract(image, sift):
    gray = np.asarray(image.convert("L"))
    points = sorted(sift.detect(gray, None), key=lambda p: p.response, reverse=True)[:MAX_POINTS]
    if not points:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8)
    points, desc = sift.compute(gray, points)
    # OpenCV's standard SIFT descriptors have integer-valued bins in [0, 255].
    packed = desc.astype(np.uint8)
    if not np.array_equal(packed, desc):
        raise ValueError("Descriptor cannot be stored losslessly in uint8.")
    xy = np.asarray([p.pt for p in points], dtype=np.float32)
    return xy, packed


def cached_count(path, stamp):
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as saved:
                if saved["stamp"].item() == stamp:
                    xy, desc = saved["xy"], saved["descriptors"]
                    n = len(desc)
                    if (n <= MAX_POINTS and xy.dtype == np.float32 and xy.shape == (n, 2)
                            and desc.dtype == np.uint8 and desc.shape == (n, 128)):
                        return n
        except (OSError, EOFError, BadZipFile, ValueError, KeyError):
            pass
    return None


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run(dataset):
    g, files, digest = baseline.read_data(dataset)
    root = baseline.ROOT / "cache" / "sift" / dataset
    sift = cv2.SIFT_create()
    summary = dict(dataset=dataset, annotation_sha256=digest, opencv=cv2.__version__,
                   max_keypoints=MAX_POINTS, descriptor_dtype="uint8", descriptor_dimension=128,
                   coordinates="float32 xy, pixels in gallery image or cropped query")
    for split, names in (("gallery", g["imlist"]), ("query", g["qimlist"])):
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        counts = []
        reused = 0
        for idx, name in enumerate(names):
            src = files[name]
            stat = src.stat()
            stamp = json.dumps([1, cv2.__version__, digest, split, idx, str(name), stat.st_size, stat.st_mtime_ns])
            path = folder / f"{idx:05d}.npz"
            count = cached_count(path, stamp)
            if count is None:
                image = baseline.rgb(src) if split == "gallery" else baseline.query_image(g, files, idx)[2]
                xy, desc = extract(image, sift)
                atomic_write(path, lambda f: np.savez(f, xy=xy, descriptors=desc, name=str(name), stamp=stamp))
                count = len(desc)
            else:
                reused += 1
            counts.append(count)
            if (idx+1) % 100 == 0 or idx+1 == len(names):
                print(f"{split} {idx+1}/{len(names)} (reused {reused})", flush=True)
        summary[split] = dict(images=len(counts), descriptors=sum(counts),
                              zero_keypoint_images=sum(n == 0 for n in counts),
                              max_observed=max(counts, default=0))
    path = root / "summary.json"
    atomic_write(path, lambda f: f.write(json.dumps(summary, indent=2).encode("utf-8")))
    print(json.dumps(summary, indent=2), flush=True)
    print("SIFT cache complete:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["roxford5k", "rparis6k"])
    run(parser.parse_args().dataset)
