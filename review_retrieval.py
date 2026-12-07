"""Build E3 visual review sheets from full DINOv2 and OpenCLIP feature caches."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS = {"DINOv2": "dinos14_518_cls_full", "OpenCLIP": "openclip_b32_full"}
COLORS = {"OK": "#117744", "ERR": "#be2222", "IGNORE": "#888888"}


def ranking(path, count, queries, digest):
    with np.load(path, allow_pickle=False) as f:
        recorded = (json.loads(f["meta"].item())["annotation"] if "meta" in f
                    else f["annotation"].item())
        if digest != recorded or not np.array_equal(f["ids"], np.arange(count)):
            raise ValueError(f"Annotation or gallery order mismatch: {path}")
        g, q = f["gallery"], f["query"]
    if q.shape[0] != queries or g.shape[0] != count:
        raise ValueError(f"Wrong number of images: {path}")
    return np.argsort(-(g @ q.T), axis=0, kind="stable")[:10]


def panel_tile(canvas, draw, image, x, y, label, color):
    tile = ImageOps.contain(image.convert("RGB"), (136, 104))
    canvas.paste(tile, (x + (144 - tile.width)//2, y + (112 - tile.height)//2))
    draw.rectangle((x, y, x + 143, y + 111), outline=color, width=4)
    draw.text((x + 3, y + 115), label, fill=color)


def run(dataset, protocol):
    import baseline
    data, files, digest = baseline.read_data(dataset)
    names, queries = data["imlist"], data["qimlist"]
    top = {model: ranking(ROOT / "cache" / f"{dataset}_{key}.npz", len(names), len(queries), digest)
           for model, key in MODELS.items()}
    ground = baseline.protocol(data["gnd"], protocol == "Hard")
    out = ROOT / "figs" / "e3" / dataset / protocol.lower()
    out.mkdir(parents=True, exist_ok=True)
    hits, summaries = [], []
    for qi, name in enumerate(queries):
        positives, ignored = set(ground[qi]["ok"]), set(ground[qi]["junk"])
        canvas = Image.new("RGB", (1490, 450), "white")
        draw = ImageDraw.Draw(canvas)
        panel_tile(canvas, draw, baseline.query_image(data, files, qi)[2], 8, 6,
                   f"Query {qi:02d}", "#252525")
        draw.text((168, 20), f"{dataset}  |  {protocol}  |  {name}", fill="black")
        draw.text((168, 48), "OK: relevant    ERR: incorrect    IGNORE: excluded by protocol", fill="black")
        draw.text((168, 70), "Original top 10, in retrieval order. Numbers below images are gallery IDs.", fill="black")
        counts = {}
        for row, (model, ranks) in enumerate(top.items()):
            y = 162 + row * 147
            draw.text((8, y - 17), model, fill="black")
            counts[model] = 0
            for rank, idx in enumerate(ranks[:, qi], start=1):
                label = "OK" if idx in positives else ("IGNORE" if idx in ignored else "ERR")
                counts[model] += int(label == "ERR")
                panel_tile(canvas, draw, baseline.rgb(files[names[idx]]), 8 + (rank-1)*148, y,
                           f"{rank}. {label} #{idx}", COLORS[label])
                hits.append([qi, name, model, rank, idx, names[idx], label])
        image_name = f"query_{qi:02d}.jpg"
        canvas.save(out / image_name, quality=88)
        summaries.append([qi, name, counts["DINOv2"], counts["OpenCLIP"], image_name])
        if (qi+1) % 10 == 0:
            print(f"{dataset}: {qi+1}/{len(queries)} comparison images", flush=True)

    for filename, header, rows in [
        ("queries.csv", ["query_id","query_name","DINOv2_top10_errors","OpenCLIP_top10_errors","image"], summaries),
        ("top10.csv", ["query_id","query_name","method","rank","gallery_id","gallery_name","label"], hits)
    ]:
        with (out / filename).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    print("E3 review ready:", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=["roxford5k", "rparis6k"], required=True)
    cli.add_argument("--protocol", choices=["Medium","Hard"], default="Medium")
    args = cli.parse_args()
    run(args.dataset, args.protocol)
