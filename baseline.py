"""First DINOv2 retrieval experiment. Run from any directory."""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL = "facebook/dinov2-small"


def rgb(path):
    with Image.open(path) as img:
        return img.convert("RGB")


def dataset_dir(dataset):
    """Find one annotation and image directory for this dataset."""
    candidates = (ROOT / "raw" / dataset, ROOT / dataset)
    for base in candidates:
        if (base / f"gnd_{dataset}.pkl").is_file() and any(
            p.is_file() for p in (base / "jpg").rglob("*.jpg", case_sensitive=False)
        ):
            return base
    tried = " or ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Missing gnd_{dataset}.pkl or jpg/ images under {tried}")


def read_data(dataset, base=None):
    base = dataset_dir(dataset) if base is None else base
    annotation = base / f"gnd_{dataset}.pkl"
    if not annotation.exists():
        raise SystemExit(f"Missing official annotation: {annotation}")
    # Only load the annotation obtained from the official RevisitOP project.
    blob = annotation.read_bytes()
    g = pickle.loads(blob, encoding="latin1")
    if len(g["qimlist"]) != 70 or len(g["gnd"]) != 70:
        raise ValueError("Expected the revisited benchmark with 70 queries.")
    files = {}
    for path in (base / "jpg").rglob("*"):
        if path.is_file() and path.suffix.lower() == ".jpg":
            if path.stem in files:
                raise ValueError(f"Duplicate filename: {path}")
            files[path.stem] = path
    ids = list(g["imlist"]) + list(g["qimlist"])
    missing = [name for name in ids if name not in files]
    if missing:
        raise SystemExit(f"Missing {len(missing)} official images under {base / 'jpg'}; first: {missing[:3]}")
    print(f"Gallery={len(g['imlist'])}  Queries={len(g['qimlist'])}  Missing=0")
    return g, files, hashlib.sha256(blob).hexdigest()


def query_image(g, files, idx):
    image = rgb(files[g["qimlist"][idx]])
    box = tuple(float(v) for v in g["gnd"][idx]["bbx"])
    return image, box, image.crop(box)


def panel(items, out, cols):
    w, h = 212, 170
    sheet = Image.new("RGB", (cols*w, ((len(items)+cols-1)//cols)*h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (im, title) in enumerate(items):
        x, y = (i % cols)*w, (i // cols)*h
        tile = ImageOps.contain(im, (w-8, h-30))
        sheet.paste(tile, (x+(w-tile.width)//2, y+4))
        draw.text((x+4,y+h-23),title,fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out)


def extract(g, files, indices, queries, side, pooling, out, digest):
    import torch
    import transformers
    from transformers import AutoModel
    from torchvision.transforms.functional import normalize, to_tensor
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Run the GPU check in the guide.")
    torch.manual_seed(0)
    model = AutoModel.from_pretrained(MODEL).eval().to("cuda")

    @torch.inference_mode()
    def vector(im):
        # Preserve aspect ratio up to rounding each axis to the 14-pixel patch grid.
        scale = side / max(im.size)
        shape = tuple(max(14, round(n*scale/14)*14) for n in im.size)
        im = im.resize(shape, Image.Resampling.BICUBIC)
        pixels = normalize(to_tensor(im), [0.485,0.456,0.406], [0.229,0.224,0.225])
        tokens = model(pixel_values=pixels.unsqueeze(0).to("cuda")).last_hidden_state
        if pooling == "cls":
            feature = tokens[:,0]
        else:
            feature = tokens[:,1:].clamp_min(1e-6).pow(3).mean(dim=1).pow(1/3)
        return torch.nn.functional.normalize(feature, dim=1)[0].cpu().numpy()

    gallery = []
    for n, idx in enumerate(indices, 1):
        gallery.append(vector(rgb(files[g["imlist"][idx]])))
        if n % 100 == 0:
            print(f"Gallery {n}/{len(indices)}", flush=True)
    query = [vector(query_image(g, files, i)[2]) for i in queries]
    meta = dict(annotation=digest, model=MODEL, revision=getattr(model.config, "_commit_hash", None),
                torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                side=side, pooling=pooling, seed=0, resize="long side / nearest 14, bicubic", dtype="float32")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, gallery=np.stack(gallery), query=np.stack(query), ids=indices, meta=json.dumps(meta))
    os.replace(tmp, out)


def protocol(ground, hard):
    result = []
    for row in ground:
        e, h, j = (np.asarray(row[k], dtype=int) for k in ("easy", "hard", "junk"))
        result.append(dict(ok=h if hard else np.r_[e,h], junk=np.r_[j,e] if hard else j))
    return result


def run(args):
    g, files, digest = read_data(args.dataset)
    original, box, crop = query_image(g, files, 0)
    figs = ROOT / "figs" / args.dataset
    if args.stage == "check":
        ImageDraw.Draw(original).rectangle(box, outline="red", width=5)
        panel([(original,"Query 0: official box"), (crop,"Cropped query")], figs / "query_crop.jpg", 2)
        return
    small = args.stage == "smoke"
    indices = np.arange(len(g["imlist"]))
    if small:
        indices = np.sort(np.random.default_rng(0).choice(indices, min(100,len(indices)), replace=False))
    queries = range(1 if small else len(g["gnd"]))
    key = f"{args.dataset}_dinos14_{args.side}_{args.pooling}_{'smoke' if small else 'full'}"
    cache = ROOT / "cache" / (key + ".npz")
    if not cache.exists():
        if args.stage == "score":
            raise SystemExit("Run full first to create the feature cache.")
        extract(g, files, indices, queries, args.side, args.pooling, cache, digest)
    with np.load(cache, allow_pickle=False) as f:
        gallery, query, ids = f["gallery"], f["query"], f["ids"]
        meta = json.loads(f["meta"].item())
    if meta["annotation"] != digest or not np.array_equal(ids, indices) or len(query) != len(queries):
        raise ValueError(f"Cache mismatch. Move {cache} aside and rerun.")
    start = time.perf_counter()
    scores = gallery @ query.T
    ranks = np.argsort(-scores, axis=0, kind="stable")
    time_ms = (time.perf_counter()-start)*1000/len(queries)
    items = [(crop, "Query 0")]
    for k, local in enumerate(ranks[:10,0], 1):
        name = g["imlist"][ids[local]]
        items.append((rgb(files[name]), f"#{k}  {scores[local,0]:.3f}"))
    panel(items, figs / (key + "_top10.jpg"), 4)
    if small:
        print("Smoke run complete (100-image subset).")
        return
    official = ROOT / "third_party" / "revisitop" / "python"
    if not (official / "evaluate.py").exists():
        raise SystemExit(f"Missing {official / 'evaluate.py'}. Install official code, then rerun score.")
    sys.path.insert(0, str(official))
    from evaluate import compute_map
    results = dict(settings=meta, dataset=args.dataset, gallery=len(gallery), queries=len(query),
                   dimension=gallery.shape[1], bytes_per_image=gallery[0].nbytes,
                   batch_cpu_search_ms_per_query=time_ms, metrics_percent={})
    for label in ("Medium","Hard"):
        m, _, p, _ = compute_map(ranks, protocol(g["gnd"],label=="Hard"), [10])
        results["metrics_percent"][label] = {"mAP":float(100*m), "mP@10":float(100*p[0])}
    dest = ROOT / "results" / (key + ".json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results["metrics_percent"],indent=2), dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["check","smoke","full","score"])
    parser.add_argument("--dataset", choices=["roxford5k","rparis6k"],default="roxford5k")
    parser.add_argument("--side",type=int,default=518)
    parser.add_argument("--pooling",choices=["cls","gem"],default="cls")
    args = parser.parse_args()
    if args.side < 14 or args.side % 14:
        parser.error("--side must be a positive multiple of 14.")
    run(args)
