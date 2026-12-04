"""Download official annotation and evaluator; import local JPEG archive(s)."""
import argparse
import base64
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
BLOB = "dc287fdbd9061e120d37a3ebe454ab16da6b5bee"


def fetch(url):
    with urlopen(Request(url,headers={"User-Agent":"Course-retrieval/1.0"}), timeout=60) as r:
        return r.read()


def evaluator_ok(data):
    header = b"blob " + str(len(data)).encode() + b"\0"
    return hashlib.sha1(header + data).hexdigest() == BLOB


def official(dataset, base):
    dest = ROOT / "third_party" / "revisitop" / "python" / "evaluate.py"
    if not dest.exists() or not evaluator_ok(dest.read_bytes()):
        try:
            data = fetch("https://raw.githubusercontent.com/filipradenovic/revisitop/master/python/evaluate.py")
        except OSError:
            data = b""
        if not evaluator_ok(data):
            obj = json.loads(fetch("https://api.github.com/repos/filipradenovic/revisitop/git/blobs/" + BLOB))
            data = base64.b64decode(obj["content"])
        if not evaluator_ok(data):
            raise ValueError("Official evaluator checksum mismatch.")
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    ann = base / f"gnd_{dataset}.pkl"
    if not ann.exists():
        data = fetch(f"https://cmp.felk.cvut.cz/revisitop/data/datasets/{dataset}/{ann.name}")
        if data.lstrip().startswith(b"<") or len(data) < 1000:
            raise ValueError("The annotation download did not return the official pickle.")
        temp = ann.with_suffix(".part")
        temp.write_bytes(data)
        temp.replace(ann)
    print("Official scorer and annotation:", dest.name, ann.name)


def unpack(archive, jpg):
    count = 0
    with tarfile.open(archive, "r:*") as tf:
        for entry in tf:
            name = Path(entry.name).name
            if not entry.isfile() or Path(name).suffix.lower() != ".jpg":
                continue
            target = jpg / name
            if not target.exists() or target.stat().st_size != entry.size:
                tmp = target.with_suffix(".part")
                with tf.extractfile(entry) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                tmp.replace(target)
            count += 1
    print(f"{archive}: {count} JPEG entries")
    if not count:
        raise ValueError("The selected archive contained no JPEG images.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["roxford5k","rparis6k"],default="roxford5k")
    p.add_argument("--archive", type=Path, nargs="+",default=[])
    args = p.parse_args()
    base = ROOT / "raw" / args.dataset
    jpg = base / "jpg"
    jpg.mkdir(parents=True,exist_ok=True)
    official(args.dataset,base)
    for archive in args.archive:
        unpack(archive,jpg)
