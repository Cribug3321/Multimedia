"""Course option A: average query expansion on full DINOv2 features."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np


def evaluate_dataset(project, dataset, baseline, search, compute_map):
    data, _, digest = baseline.read_data(dataset)
    path = project / "cache" / f"{dataset}_dinos14_518_cls_full.npz"
    with np.load(path, allow_pickle=False) as cache:
        meta = json.loads(cache["meta"].item())
        if meta["annotation"] != digest or not np.array_equal(
            cache["ids"], np.arange(len(data["imlist"]))
        ):
            raise ValueError(f"Cache order or annotation mismatch: {path}")
        gallery, query = cache["gallery"], cache["query"]
    for vectors in (gallery, query):
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError(f"Expected normalized DINOv2 features: {path}")

    search(gallery, query, data)  # Warm up CPU and BLAS before measurement.
    times = {k: [] for k in (0, 1, 3, 5, 10)}
    orders = {}
    for _ in range(5):
        first, first_ms = search(gallery, query, data)
        orders[0] = first
        times[0].append(first_ms)
        for k in (1, 3, 5, 10):
            start = perf_counter()
            neighbors = gallery[first[:k].T]
            expanded = query + neighbors.sum(axis=1)
            expanded /= np.linalg.norm(expanded, axis=1, keepdims=True)
            orders[k], _ = search(gallery, expanded, data)
            extra_ms = (perf_counter() - start) * 1000 / len(query)
            times[k].append(extra_ms)

    rows = []
    for k, ranks in orders.items():
        extra = np.asarray(times[k]) if k else np.zeros(len(times[0]))
        row = dict(dataset=dataset, k=k)
        for protocol in ("Medium", "Hard"):
            gt = baseline.protocol(data["gnd"], protocol == "Hard")
            ap, _, precision, _ = compute_map(ranks, gt, [10])
            row[f"{protocol}_mAP_pct"] = float(ap * 100)
            row[f"{protocol}_mP_at_10_pct"] = float(precision[0] * 100)
        row["Hard_gain_pp"] = row["Hard_mAP_pct"] - rows[0]["Hard_mAP_pct"] if k else 0.0
        row["extra_ms_per_query"] = float(np.median(extra))
        row["total_ms_per_query"] = float(np.median(np.asarray(times[0]) + extra))
        rows.append(row)
        print(f"{dataset} k={k:2d}  M={row['Medium_mAP_pct']:.2f}  "
              f"H={row['Hard_mAP_pct']:.2f}  Hard gain={row['Hard_gain_pp']:+.2f} pp  "
              f"extra={row['extra_ms_per_query']:.3f} ms/query")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset", choices=("roxford5k", "rparis6k", "both"), default="both")
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    sys.path.insert(0, str(project / "third_party" / "revisitop" / "python"))
    import baseline
    from run_eval import search
    from evaluate import compute_map

    datasets = ("roxford5k", "rparis6k") if args.dataset == "both" else (args.dataset,)
    rows = []
    for dataset in datasets:
        rows.extend(evaluate_dataset(project, dataset, baseline, search, compute_map))
    out = args.output_dir or project / "results" / "option_a"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"aqe_{args.dataset}"
    with (out / f"{stem}.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / f"{stem}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows under {out}")


if __name__ == "__main__":
    main()
