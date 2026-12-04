"""Train two shared VLAD vocabularies using only cached gallery SIFT descriptors."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATASETS = ("roxford5k", "rparis6k")
PER_GALLERY = 500_000
SEED = 42


def sample_gallery(folder, quota, rng):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    gallery = summary["gallery"]
    files = sorted((folder / "gallery").glob("*.npz"))
    if len(files) != gallery["images"]:
        raise ValueError(f"{folder}: gallery file count disagrees with summary.json")
    chosen = np.sort(rng.choice(gallery["descriptors"], quota, replace=False))
    sample = np.empty((quota, 128), dtype=np.uint8)
    offset = written = 0
    for i, file in enumerate(files, start=1):
        with np.load(file, allow_pickle=False) as cache:
            desc = cache["descriptors"]
        if desc.ndim != 2 or desc.shape[1] != 128 or desc.dtype != np.uint8:
            raise ValueError(f"Unexpected SIFT shape or dtype in {file}")
        end = offset + len(desc)
        stop = chosen.searchsorted(end)
        sample[written:stop] = desc[chosen[written:stop] - offset]
        offset, written = end, stop
        if i % 1000 == 0 or i == len(files):
            print(f"{folder.name}: {i}/{len(files)} images, {written:,} descriptors sampled", flush=True)
    if offset != gallery["descriptors"] or written != quota:
        raise ValueError(f"{folder}: descriptor count disagrees with summary.json")
    return sample


def make_assigner(sample):
    # Keep the sample on the GPU across iterations when CUDA is available.
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        torch.set_float32_matmul_precision("highest")
        x = torch.from_numpy(sample).to(device="cuda", dtype=torch.float32)

        @torch.inference_mode()
        def assign(centers):
            c = torch.from_numpy(centers).to("cuda")
            bias = (c * c).sum(dim=1) * 0.5
            labels = [(batch @ c.T - bias).argmax(dim=1) for batch in x.split(8192)]
            return torch.cat(labels).cpu().numpy()

        return assign, torch.cuda.get_device_name()

    def assign(centers):
        bias = (centers * centers).sum(axis=1) * 0.5
        labels = np.empty(len(sample), dtype=np.int64)
        for start in range(0, len(sample), 8192):
            batch = sample[start:start + 8192].astype(np.float32)
            labels[start:start + len(batch)] = (batch @ centers.T - bias).argmax(axis=1)
        return labels

    return assign, "CPU (NumPy)"


def train(sample, assign, k, seed, max_iter=25):
    rng = np.random.default_rng(seed)
    centers = sample[rng.choice(len(sample), k, replace=False)].astype(np.float32)
    for iteration in range(1, max_iter + 1):
        labels = assign(centers)
        counts = np.bincount(labels, minlength=k)
        active = counts > 0
        order = np.argsort(labels, kind="stable")
        starts = np.cumsum(counts[active]) - counts[active]
        sums = np.add.reduceat(sample[order], starts, axis=0, dtype=np.float64)
        new = np.empty_like(centers)
        new[active] = sums / counts[active, None]
        if not active.all():
            new[~active] = sample[rng.choice(len(sample), (~active).sum(), replace=False)]
        shift = float(np.linalg.norm(new - centers, axis=1).max())
        centers = new
        print(f"K={k} iteration {iteration}/{max_iter}, max center shift={shift:.4f}", flush=True)
        if active.all() and shift < 0.01:
            break
    return centers, iteration


def main():
    rng = np.random.default_rng(SEED)
    sample = np.concatenate([
        sample_gallery(ROOT / "cache" / "sift" / name, PER_GALLERY, rng) for name in DATASETS
    ])
    digest = hashlib.sha256(sample).hexdigest()
    assign, device = make_assigner(sample)
    print(f"Training on {device} with {len(sample):,} gallery descriptors.", flush=True)
    out = ROOT / "cache" / "vocab"
    out.mkdir(exist_ok=True, parents=True)
    for k in (64, 256):
        centers, iters = train(sample, assign, k, SEED + k)
        dest = out / f"vlad_k{k}.npz"
        meta = dict(datasets=DATASETS, split="gallery", per_gallery=PER_GALLERY,
                    sample_seed=SEED, init_seed=SEED + k, sample_sha256=digest,
                    iterations=iters, device=device, method="Lloyd k-means on raw SIFT")
        temp = dest.with_suffix(".tmp.npz")
        np.savez(temp, centers=centers, metadata=json.dumps(meta))
        with np.load(temp, allow_pickle=False) as saved:
            assert saved["centers"].shape == (k, 128) and np.isfinite(saved["centers"]).all()
        temp.replace(dest)
        print(f"Saved {dest}  centers={centers.shape}", flush=True)
    print("Vocabulary training complete.")


if __name__ == "__main__":
    main()
