"""Interactive DINOv2 instance retrieval. Start with streamlit run retrieval_demo.py."""
import hashlib
import json
import re
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

import baseline
from dino_encoder import encode_image

ROOT = Path(__file__).resolve().parent
CACHE_PATTERN = re.compile(r"(roxford5k|rparis6k)_dinos14_(\d+)_(cls|gem)_(full|smoke)")
DATASETS = {"roxford5k": "ROxford5k", "rparis6k": "RParis6k"}
STATUS = {"ok": "🟢 相关", "junk": "⚪ 忽略", "other": "🔴 错误"}


def stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def describe(path):
    dataset, side, pooling, scope = CACHE_PATTERN.fullmatch(path.stem).groups()
    return f"{DATASETS[dataset]} · {side} px · {pooling.upper()} · " + ("完整图库" if scope == "full" else "小样本")


@st.cache_resource(max_entries=3, show_spinner="正在读取图库特征与官方标注…")
def load_index(path, cache_stamp, annotation, annotation_stamp):
    dataset, side, pooling, scope = CACHE_PATTERN.fullmatch(path.stem).groups()
    data, files, digest = baseline.read_data(dataset, annotation.parent)
    with np.load(path, allow_pickle=False) as f:
        gallery, queries, ids = f["gallery"], f["query"], f["ids"]
        meta = json.loads(f["meta"].item())
    count = len(data["imlist"])
    if scope == "full":
        expected_ids = np.arange(count)
        query_count = len(data["qimlist"])
    else:
        expected_ids = np.sort(np.random.default_rng(0).choice(count, min(100, count), replace=False))
        query_count = 1
    expected_meta = {"model": baseline.MODEL, "side": int(side), "pooling": pooling, "annotation": digest}
    if (any(meta.get(k) != v for k, v in expected_meta.items())
            or not np.issubdtype(ids.dtype, np.integer) or not np.array_equal(ids, expected_ids)
            or gallery.shape != (len(expected_ids), 384) or queries.shape != (query_count, 384)):
        raise ValueError("缓存的模型、标注、图片顺序或特征形状与实验配置不一致。")
    for vectors in (gallery, queries):
        if (vectors.dtype != np.float32 or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
            raise ValueError("缓存应包含已做 L2 归一化的 float32 特征。")
    return data, files, ids, gallery, queries, meta


@st.cache_resource(max_entries=2, show_spinner="正在加载 DINOv2 查询模型…")
def load_model(revision):
    import torch
    from transformers import AutoModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoModel.from_pretrained(baseline.MODEL, revision=revision).eval().to(device)


def benchmark_metrics(path, dataset, meta, n, q):
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result["dataset"] != dataset or result["settings"] != meta
            or result["gallery"] != n or result["queries"] != q):
        raise ValueError("评测 JSON 与当前特征缓存不匹配。")
    metrics = result["metrics_percent"]
    for protocol in ("Medium", "Hard"):
        for key in ("mAP", "mP@10"):
            if not 0 <= metrics[protocol][key] <= 100:
                raise ValueError("评测指标超出百分数范围。")
    return metrics


@st.cache_data(max_entries=256, show_spinner=False)
def thumbnail(path, file_stamp):
    with Image.open(path) as im:
        return ImageOps.pad(im.convert("RGB"), (352, 224), method=Image.Resampling.LANCZOS,
                            color="#f1f0ec")


def search(gallery, query):
    scores = gallery @ query
    indices = np.argsort(-scores, kind="stable")[:10]
    return indices, scores[indices]


def main():
    st.set_page_config(page_title="地标图像检索", layout="wide")
    st.html("""<style>
        [data-testid="stMainBlockContainer"] {padding-top: 2.5rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {border-top: 2px solid #377878; padding-top: .5rem;}
        [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
        [data-testid="stImage"] img {border-radius: .4rem;}
    </style>""")
    st.title("地标图像检索")
    st.caption("DINOv2 ViT-S/14　·　以图搜图　·　余弦相似度排序")
    paths = [p for p in (ROOT / "cache").glob("*.npz") if CACHE_PATTERN.fullmatch(p.stem)]
    paths.sort(key=lambda p: ("_full" not in p.stem, "roxford" not in p.stem,
                              "_518_cls_" not in p.stem, p.name))
    if not paths:
        st.info("当前项目没有 DINOv2 特征缓存。请在项目根目录运行下方命令，完成后刷新页面。")
        st.code(r".\.venv\Scripts\python.exe baseline.py full", language="powershell")
        return

    sidebar, results = st.columns([1, 3], gap="large")
    with sidebar:
        st.subheader("查询设置")
        cache = st.selectbox("图库与特征配置", paths, format_func=describe)
        dataset, side, pooling, scope = CACHE_PATTERN.fullmatch(cache.stem).groups()
        try:
            annotation = baseline.dataset_dir(dataset) / f"gnd_{dataset}.pkl"
            signature = (str(cache), stamp(cache), annotation, stamp(annotation))
            data, files, ids, gallery, queries, meta = load_index(cache, *signature[1:])
        except (SystemExit, OSError, ValueError, KeyError) as exc:
            st.error(f"图库加载失败：{exc}")
            return
        mode = st.radio("查询来源", ["官方查询图", "上传图片"], horizontal=True)
        official = mode == "官方查询图"
        if official:
            qi = st.selectbox("查询编号", range(len(queries)),
                              format_func=lambda i: f"Q{i:02d} · {data['qimlist'][i]}")
            protocol = st.radio("相关性判定", ["Medium", "Hard"], horizontal=True)
            identity = (*signature, "official", qi)
        else:
            upload = st.file_uploader("选择一张建筑照片", type=["jpg", "jpeg", "png", "webp"])
            if upload is None:
                results.info("上传照片后，会在所选图库中检索最相似的 10 张图片。")
                return
            blob = upload.getvalue()
            identity = (*signature, "upload", hashlib.sha256(blob).hexdigest())

    if st.session_state.get("query_identity") != identity:
        try:
            start = time.perf_counter()
            if official:
                image = baseline.query_image(data, files, qi)[2]
                query = queries[qi]
            else:
                with Image.open(BytesIO(blob)) as src:
                    if src.width * src.height > 24_000_000:
                        raise ValueError("图片超过 2400 万像素，请缩小后重试。")
                    image = ImageOps.exif_transpose(src).convert("RGB")
                model = load_model(meta.get("revision"))
                query = encode_image(model, image, int(side), pooling)
            rank_start = time.perf_counter()
            order, scores = search(gallery, query)
            end = time.perf_counter()
            preview = ImageOps.contain(image, (420, 250))
            st.session_state.query_result = (preview, order, scores, (end-start)*1000,
                                             (end-rank_start)*1000)
            st.session_state.query_identity = identity
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError,
                RuntimeError, ImportError) as exc:
            st.error(f"查询失败：{exc}")
            return

    preview, order, scores, response_ms, rank_ms = st.session_state.query_result
    with sidebar:
        st.image(preview, caption="官方标注框内的查询区域" if official else "上传的查询图")
        st.caption("官方查询复用裁剪区域的缓存特征。" if official else "上传图片按整图实时提取特征。")
        st.divider()
        st.markdown("**基准评测**")
        if scope == "full":
            try:
                metrics = benchmark_metrics(ROOT / "results" / f"{cache.stem}.json",
                                            dataset, meta, len(gallery), len(queries))
            except (KeyError, ValueError, TypeError, OSError) as exc:
                st.warning(f"评测结果不可用：{exc}")
                metrics = None
            if metrics is not None:
                rows = [f"| {p} | {metrics[p]['mAP']:.1f}% | {metrics[p]['mP@10']:.1f}% |"
                        for p in ("Medium", "Hard")]
                st.markdown("\n".join(["| 协议 | mAP | mP@10 |", "|---|---:|---:|", *rows]))
                st.caption(f"{DATASETS[dataset]} 全部 {len(queries)} 个官方查询的离线结果。")
            else:
                st.caption("生成匹配的官方评测结果后即可显示 mAP、mP@10。")
                st.code(f"python baseline.py score --dataset {dataset} --side {side} --pooling {pooling}")
        else:
            st.caption("当前为小样本检索。正式 mAP 请查看完整图库。")

    with results:
        st.subheader("Top-10 检索结果")
        a, b, c = st.columns(3)
        a.metric("图库图片", f"{len(gallery):,} 张")
        b.metric("本次响应", f"{response_ms:.1f} ms")
        c.metric("相似度计算与排序", f"{rank_ms:.2f} ms")
        st.caption("响应计时从服务端处理查询到产生排名，首次上传含模型加载。缩略图渲染与浏览器传输另计。")
        if official:
            ground = baseline.protocol([data["gnd"][qi]], protocol == "Hard")[0]
            positive, ignored = set(ground["ok"]), set(ground["junk"])
        for offset in (0, 5):
            for j, col in enumerate(st.columns(5, gap="small")):
                i = offset + j
                idx = int(ids[order[i]])
                name = data["imlist"][idx]
                with col:
                    st.image(thumbnail(files[name], stamp(files[name])), width="stretch")
                    st.markdown(f"**#{i+1:02d}**　{scores[i]:.4f}")
                    st.text(name)
                    if official:
                        st.caption(STATUS["ok" if idx in positive else "junk" if idx in ignored else "other"])
        st.caption("分数为余弦相似度，越大越相似。"
                   + (f"颜色按 {protocol} 官方标注显示，忽略项保留原始排名。" if official
                      else "自选图片没有官方相关性标注。"))


if __name__ == "__main__":
    main()
