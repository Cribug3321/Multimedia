"""OpenCLIP image retrieval. Place next to the course project's baseline.py."""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import baseline

ROOT = Path(__file__).resolve().parent
MODEL = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
REVISION = "1a25a446712ba5ee05982a381eed697ef9b435cf"


def extract(g, files, ids, query_ids, batch_size):
    import torch
    import transformers
    from transformers import CLIPImageProcessor, CLIPModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the project Python environment.")
    torch.manual_seed(0)
    processor = CLIPImageProcessor.from_pretrained(MODEL, revision=REVISION)
    model = CLIPModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).to("cuda").eval()

    @torch.inference_mode()
    def encode(indices, get_image, tag):
        chunks = []
        for start in range(0, len(indices), batch_size):
            batch = [get_image(i) for i in indices[start:start + batch_size]]
            pixels = processor(images=batch, return_tensors="pt")["pixel_values"].to("cuda")
            features = model.get_image_features(pixel_values=pixels)
            chunks.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy())
            if start % (20 * batch_size) == 0 or start + batch_size >= len(indices):
                print(f"{tag}: {min(start + batch_size, len(indices))}/{len(indices)}", flush=True)
        return np.concatenate(chunks)

    gallery = encode(ids, lambda i: baseline.rgb(files[g["imlist"][i]]), "Gallery")
    query = encode(query_ids, lambda i: baseline.query_image(g, files, i)[2], "Queries")
    settings = dict(model=MODEL, revision=REVISION, processor=processor.to_dict(), gpu=torch.cuda.get_device_name(0),
                    torch=str(torch.__version__), transformers=transformers.__version__, batch_size=batch_size, seed=0)
    return gallery, query, settings


def run(args):
    g, files, digest = baseline.read_data(args.dataset)
    ids = np.arange(len(g["imlist"]))
    smoke = args.stage == "smoke"
    if smoke:
        ids = np.sort(np.random.default_rng(0).choice(ids, min(len(ids), 100), replace=False))
    query_ids = range(1 if smoke else len(g["gnd"]))
    key = f"{args.dataset}_openclip_b32_{'smoke' if smoke else 'full'}"
    cache = ROOT / "cache" / (key + ".npz")
    if not cache.exists():
        gallery, query, settings = extract(g, files, ids, query_ids, args.batch_size)
        cache.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".npz", dir=cache.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            np.savez(tmp, gallery=gallery, query=query, ids=ids, annotation=digest, settings=json.dumps(settings))
            os.replace(tmp, cache)
        finally:
            tmp.unlink(missing_ok=True)
    with np.load(cache, allow_pickle=False) as f:
        gallery, query, settings = f["gallery"], f["query"], json.loads(f["settings"].item())
        if (f["annotation"].item() != digest or not np.array_equal(f["ids"], ids)
                or settings["revision"] != REVISION or query.shape[0] != len(query_ids)):
            raise ValueError(f"Cache mismatch. Move {cache} aside and retry.")
    start = time.perf_counter()
    scores = gallery @ query.T
    ranks = np.argsort(-scores, axis=0, kind="stable")
    search_ms = 1000 * (time.perf_counter() - start) / len(query_ids)
    items = [(baseline.query_image(g, files, 0)[2], "Query 0")]
    for pos, idx in enumerate(ranks[:10, 0], 1):
        im = baseline.rgb(files[g["imlist"][ids[idx]]])
        items.append((im, f"#{pos}  {scores[idx, 0]:.3f}"))
    baseline.panel(items, ROOT / "figs" / args.dataset / (key + "_top10.jpg"), 4)
    if smoke:
        print("Smoke run complete (100-image subset).")
        return

    sys.path.insert(0, str(ROOT / "third_party" / "revisitop" / "python"))
    from evaluate import compute_map
    metrics = {}
    for label in ("Medium", "Hard"):
        m, _, p, _ = compute_map(ranks, baseline.protocol(g["gnd"], label == "Hard"), [10])
        metrics[label] = {"mAP":float(100 * m), "mP@10":float(100 * p[0])}
    result = dict(metrics_percent=metrics, dataset=args.dataset, settings=settings, gallery=len(gallery),
                  queries=len(query), dimension=int(gallery.shape[1]), bytes_per_image=gallery[0].nbytes,
                  batch_cpu_search_ms_per_query=search_ms)
    path = ROOT / "results" / (key + ".json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["smoke", "full"])
    parser.add_argument("--dataset", choices=["roxford5k", "rparis6k"], default="roxford5k")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    run(args)
