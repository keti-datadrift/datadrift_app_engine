"""Build and execute a generic Marqo public fashion Dataset Anatomy Jupyter Notebook."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ATTR_DIR = HERE.parent / "attribute_embedding"
for path in (HERE,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
if str(ATTR_DIR) not in sys.path:
    sys.path.append(str(ATTR_DIR))

from protocol import MODEL_ID, PROJECT_ID  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "mood_axis_alignment" / "dataset_anatomy"

PUBLIC_DATASETS: dict[str, dict[str, Any]] = {
    "marqo_gs": {
        "hf_id": "Marqo/marqo-gs-woman-fashion",
        "label": "Marqo-GS Woman",
        "config": "default",
        "split": "zero_shot",
        "total_rows": 131705,
    },
    "kagl": {
        "hf_id": "Marqo/KAGL",
        "label": "Marqo-KAGL",
        "config": "default",
        "split": "data",
        "total_rows": 44434,
    },
    "fashion200k": {
        "hf_id": "Marqo/fashion200k",
        "label": "Marqo-Fashion200k",
        "config": "default",
        "split": "data",
        "total_rows": 201624,
    },
    "polyvore": {
        "hf_id": "Marqo/polyvore",
        "label": "Marqo-Polyvore",
        "config": "default",
        "split": "data",
        "total_rows": 94096,
    },
}


def token_category_entropy(
    rows: list[dict[str, Any]],
    token_patterns: dict[str, str],
    *,
    text_key: str = "text_joined",
    cat_key: str = "category_norm",
) -> dict[str, dict[str, float]]:
    """Compute document frequency and conditional Shannon entropy H(Category | Token) in bits."""
    total_docs = max(len(rows), 1)
    compiled = {name: re.compile(pattern, flags=re.IGNORECASE) for name, pattern in token_patterns.items()}
    out: dict[str, dict[str, float]] = {}
    for name, regex in compiled.items():
        cat_counts: dict[str, int] = {}
        doc_freq = 0
        for row in rows:
            text = str(row.get(text_key) or "")
            if regex.search(text):
                doc_freq += 1
                cat = str(row.get(cat_key) or "unknown").strip().lower() or "unknown"
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
        entropy = 0.0
        if doc_freq > 0:
            for count in cat_counts.values():
                p = count / doc_freq
                if p > 0:
                    entropy -= p * math.log2(p)
        out[name] = {
            "doc_freq": float(doc_freq),
            "doc_share": float(doc_freq / total_docs),
            "unique_cats": float(len(cat_counts)),
            "entropy_bits": float(entropy),
        }
    return out


def image_visual_stats(img_array: np.ndarray) -> dict[str, float]:
    """Compute aspect ratio and outer-10% border brightness stats to detect cutout white backgrounds."""
    arr = np.asarray(img_array, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    elif arr.ndim == 3:
        lum = arr[:, :, 0]
    else:
        lum = arr
    h, w = int(lum.shape[0]), int(lum.shape[1])
    bw = max(1, int(round(0.10 * w)))
    bh = max(1, int(round(0.10 * h)))
    border_parts = [lum[:bh, :].ravel(), lum[-bh:, :].ravel()]
    if h > 2 * bh:
        border_parts.extend([lum[bh:-bh, :bw].ravel(), lum[bh:-bh, -bw:].ravel()])
    border = np.concatenate(border_parts)
    b_mean = float(border.mean())
    b_std = float(border.std())
    return {
        "aspect_ratio": float(w / max(h, 1)),
        "border_mean": b_mean,
        "border_std": b_std,
        "is_white_bg": float(b_mean >= 235.0 and b_std <= 28.0),
    }


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def domain_gap_metrics(emb_map: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compute pairwise centroid cosine distance and 768D mean-std Frechet-proxy distance."""
    names = list(emb_map.keys())
    normed = {k: _unit_rows(v) for k, v in emb_map.items()}
    centroids, means, stds = {}, {}, {}
    for k, vecs in normed.items():
        m = vecs.mean(axis=0)
        means[k] = m
        stds[k] = vecs.std(axis=0)
        centroids[k] = m / max(float(np.linalg.norm(m)), 1e-12)

    n = len(names)
    cos_dist = np.zeros((n, n), dtype=np.float64)
    frechet_dist = np.zeros((n, n), dtype=np.float64)
    for i, ki in enumerate(names):
        for j, kj in enumerate(names):
            if i == j:
                continue
            cos_sim = float(np.clip(centroids[ki] @ centroids[kj], -1.0, 1.0))
            cos_dist[i, j] = 1.0 - cos_sim
            mu_diff = means[ki] - means[kj]
            std_diff = stds[ki] - stds[kj]
            frechet_dist[i, j] = float(np.sqrt(np.sum(mu_diff * mu_diff) + np.sum(std_diff * std_diff)))
    return {
        "names": names,
        "centroid_cosine_distance": cos_dist.tolist(),
        "frechet_proxy_distance": frechet_dist.tolist(),
    }


def _fetch_json_with_retry(url: str, retries: int = 4) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 dataset-anatomy/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def _normalize_hf_row(ds_key: str, raw: dict[str, Any]) -> dict[str, Any]:
    img_obj = raw.get("image") or {}
    img_src = img_obj.get("src", "") if isinstance(img_obj, dict) else ""
    if ds_key == "marqo_gs":
        query = str(raw.get("query") or "")
        title = str(raw.get("title") or "")
        cat = query.split()[0].lower() if query.strip() else "fashion"
        text = f"{query}. {title}".strip(". ")
        meta = {"query": query, "title": title, "item_ID": str(raw.get("item_ID") or "")}
    elif ds_key == "kagl":
        cat1 = str(raw.get("category1") or "")
        cat2 = str(raw.get("category2") or "")
        cat3 = str(raw.get("category3") or "")
        usage = str(raw.get("usage") or "")
        color = str(raw.get("baseColour") or "")
        gender = str(raw.get("gender") or "")
        season = str(raw.get("season") or "")
        txt = str(raw.get("text") or "")
        cat = cat2 or cat1 or "fashion"
        text = " | ".join(p for p in (gender, cat2, cat3, color, usage, season, txt) if p)
        meta = {"category1": cat1, "category2": cat2, "category3": cat3, "baseColour": color, "usage": usage, "season": season, "text": txt}
    elif ds_key == "fashion200k":
        cat1 = str(raw.get("category1") or "")
        cat2 = str(raw.get("category2") or "")
        cat3 = str(raw.get("category3") or "")
        txt = str(raw.get("text") or "")
        cat = cat2 or cat1 or "fashion"
        text = " | ".join(p for p in (cat1, cat2, cat3, txt) if p)
        meta = {"category1": cat1, "category2": cat2, "category3": cat3, "text": txt}
    else:
        c = str(raw.get("category") or "fashion")
        txt = str(raw.get("text") or "")
        cat = c.split(",")[0].strip() if c else "fashion"
        text = f"{c} | {txt}".strip(" |")
        meta = {"category": c, "text": txt}
    return {"dataset": ds_key, "image_src": img_src, "category_norm": cat.lower(), "text_joined": text, "meta": meta}


def _download_thumb(url: str, dest: Path) -> dict[str, float] | None:
    if not url:
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 dataset-anatomy/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw_bytes = resp.read()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            stats = image_visual_stats(np.asarray(rgb))
            rgb.thumbnail((320, 320))
            rgb.save(dest, format="JPEG", quality=88)
        return stats
    except Exception:
        return None


def prepare_cache(out_dir: Path = OUT_DIR, *, meta_per_ds: int = 800, embed_per_ds: int = 250) -> Path:
    """Fetch strided samples from 4 Marqo HF datasets, download thumbnails, and cache embeddings."""
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta_samples.json"
    vis_path = cache_dir / "visual_stats.json"
    emb_path = cache_dir / "public_embeddings.npz"

    need_fetch = not meta_path.exists() or not vis_path.exists() or not emb_path.exists()
    if not need_fetch:
        loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_dict = loaded_meta.get("meta_samples", {})
        if not all(len(meta_dict.get(k, [])) >= meta_per_ds for k in PUBLIC_DATASETS):
            need_fetch = True

    if need_fetch:
        meta_samples: dict[str, list[dict[str, Any]]] = {}
        image_records: dict[str, list[dict[str, Any]]] = {}
        visual_stats_all: dict[str, list[dict[str, float]]] = {}

        for ds_key, spec in PUBLIC_DATASETS.items():
            total = int(spec["total_rows"])
            n_chunks = meta_per_ds // 100
            max_offset = max(total - 100, 1)
            offsets = sorted({int(round(i * max_offset / max(n_chunks - 1, 1))) for i in range(n_chunks)})
            rows_norm: list[dict[str, Any]] = []
            for offset in offsets:
                q = urllib.parse.urlencode(
                    {
                        "dataset": spec["hf_id"],
                        "config": spec["config"],
                        "split": spec["split"],
                        "offset": str(offset),
                        "length": "100",
                    }
                )
                payload = _fetch_json_with_retry(f"https://datasets-server.huggingface.co/rows?{q}")
                for item in payload.get("rows", []):
                    rows_norm.append(_normalize_hf_row(ds_key, item["row"]))
                time.sleep(0.1)

            meta_samples[ds_key] = rows_norm[:meta_per_ds]
            stride_idx = np.linspace(0, len(meta_samples[ds_key]) - 1, min(embed_per_ds + 60, len(meta_samples[ds_key])), dtype=int)
            img_dir = cache_dir / "images" / ds_key
            img_dir.mkdir(parents=True, exist_ok=True)
            tasks = [(int(r_idx), meta_samples[ds_key][int(r_idx)], img_dir / f"{j:03d}.jpg") for j, r_idx in enumerate(stride_idx)]

            results = []
            with ThreadPoolExecutor(max_workers=12) as executor:
                fut_map = {executor.submit(_download_thumb, row["image_src"], dest): (r_idx, row, dest) for r_idx, row, dest in tasks}
                for fut in as_completed(fut_map):
                    r_idx, row, dest = fut_map[fut]
                    st = fut.result()
                    if st is not None and dest.exists():
                        results.append((r_idx, row, dest, st))
            results.sort(key=lambda x: x[0])
            kept_imgs, vis_list = [], []
            for r_idx, row, dest, st in results[:embed_per_ds]:
                kept_imgs.append({"meta_idx": r_idx, "image_path": str(dest), "row": row})
                vis_list.append(st)
            image_records[ds_key] = kept_imgs
            visual_stats_all[ds_key] = vis_list

        # Optionally include local reference/sample images if present
        local_sample_json = ROOT / "artifacts" / "mood_axis_alignment" / PROJECT_ID / "sample.json"
        if local_sample_json.exists():
            payload = json.loads(local_sample_json.read_text(encoding="utf-8"))
            local_stats = []
            for row in payload["items"][::8][:250]:
                p = Path(row["image_path"])
                if not p.is_absolute():
                    p = ROOT / p
                if not p.exists():
                    continue
                try:
                    with Image.open(p) as im:
                        local_stats.append(image_visual_stats(np.asarray(im.convert("RGB"))))
                except Exception:
                    continue
            if local_stats:
                visual_stats_all["local_catalog"] = local_stats

        meta_path.write_text(json.dumps({"meta_samples": meta_samples, "image_records": image_records}, ensure_ascii=False, indent=2), encoding="utf-8")
        vis_path.write_text(json.dumps(visual_stats_all, ensure_ascii=False, indent=2), encoding="utf-8")

        from representations import embed_images, load_model  # noqa: E402

        model, preprocess, _tok, device = load_model(MODEL_ID, "auto")
        emb_arrays = {
            ds_key: embed_images(
                [{"image_path": rec["image_path"]} for rec in image_records[ds_key]],
                model=model,
                preprocess=preprocess,
                device=device,
                batch_size=32,
            )
            for ds_key in PUBLIC_DATASETS
        }
        np.savez_compressed(emb_path, **emb_arrays)

    return cache_dir


def build_notebook(out_dir: Path = OUT_DIR) -> Path:
    """Create a generic Marqo public fashion Dataset Anatomy Jupyter Notebook."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "dataset_anatomy_report.ipynb"
    cells = [
        new_markdown_cell(
            """# FashionSigLIP 공개 데이터셋 구조 해부 & 도메인 갭 진단

`Marqo/marqo-fashionSigLIP` 생태계의 **4대 공개 패션 데이터셋**(`marqo-gs-woman-fashion`, `KAGL`, `fashion200k`, `polyvore`)에 대해 메타데이터 스키마·어휘 엔트로피(탐색적 관찰)·768D 시각 임베딩 도메인 분포를 분석합니다."""
        ),
        new_code_cell(
            """from __future__ import annotations
import base64, io, json, math, re, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from IPython.display import HTML, display

ROOT = Path.cwd()
while not (ROOT / "experiments" / "mood_axis_alignment").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

EXP_DIR = ROOT / "experiments" / "mood_axis_alignment"
OUT_DIR = ROOT / "artifacts" / "mood_axis_alignment" / "dataset_anatomy"
CACHE_DIR = OUT_DIR / "cache"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from protocol import MOODS, MOOD_KO, PROJECT_ID
from build_dataset_anatomy_notebook import PUBLIC_DATASETS, domain_gap_metrics, token_category_entropy

for fname in ("Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "DejaVu Sans"):
    if any(fname == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fname
        break
plt.rcParams["axes.unicode_minus"] = False

cache_payload = json.loads((CACHE_DIR / "meta_samples.json").read_text(encoding="utf-8"))
meta_samples = cache_payload["meta_samples"]
image_records = cache_payload["image_records"]
visual_stats = json.loads((CACHE_DIR / "visual_stats.json").read_text(encoding="utf-8"))
pub_emb_npz = np.load(CACHE_DIR / "public_embeddings.npz")
print("Loaded public caches:", {k: pub_emb_npz[k].shape for k in PUBLIC_DATASETS})
"""
        ),
        new_markdown_cell(
            """## 1. 공개/비공개 데이터셋 위상 및 GCL 어휘 밀도

- **비공개 학습 코퍼스:** Google WebLI 사전학습 및 Marqo 1M+ 이커머스 GCL 파인튜닝 데이터셋.
- **공개 데이터셋 구분:** `marqo-gs-woman-fashion`은 Google Shopping 수집 계열 파생셋이며, `KAGL`·`fashion200k`·`polyvore`는 외부 오픈소스를 재가공한 공식 Zero-shot 평가 벤치마크입니다."""
        ),
        new_code_cell(
            """ATTR_GROUPS = {
    "Materials": r"\b(cotton|wool|denim|leather|silk|nylon|linen|fleece|knit|tweed|corduroy|cashmere|polyester)\b",
    "Fine Details": r"\b(zip|zipper|pocket|collar|button|sleeve|hem|lace|strap|buckle|hood|pleat|print|graphic|stripe|plaid|embroider|logo)\b",
    "Silhouette": r"\b(slim|oversized|relaxed|wide|straight|cropped|fitted|loose|baggy|tailored|boxy|maxi|midi|mini)\b",
    "Style Keyword": r"\b(casual|formal|minimal|street|streetwear|vintage|grunge|classic|preppy|techwear|gorpcore|sport|ethnic|party|elegant|urban)\b",
    "Color": r"\b(black|white|blue|navy|red|green|gray|grey|beige|brown|pink|purple|yellow|khaki|ivory|olive|charcoal)\b",
}
ds_keys = list(PUBLIC_DATASETS.keys())
ds_labels = [PUBLIC_DATASETS[k]["label"] for k in ds_keys]
all_public_rows = [r for k in ds_keys for r in meta_samples[k]]
density_mat = np.zeros((len(ds_keys), len(ATTR_GROUPS)), dtype=np.float64)
for i, k in enumerate(ds_keys):
    rows = meta_samples[k]
    for j, (_, pat) in enumerate(ATTR_GROUPS.items()):
        rx = re.compile(pat, re.IGNORECASE)
        density_mat[i, j] = (sum(1 for r in rows if rx.search(str(r["text_joined"]))) / max(len(rows), 1)) * 100.0

pure_style = {
    "minimal": r"\b(minimal|minimalist|normcore)\b",
    "street": r"\b(street|streetwear|urban)\b",
    "techwear": r"\b(techwear|gorpcore)\b",
    "grunge": r"\b(grunge|vintage)\b",
    "classic": r"\b(classic|preppy)\b",
}
print("Pure style entropy:", token_category_entropy(all_public_rows, pure_style))

fig, ax = plt.subplots(figsize=(8.0, 4.2))
im = ax.imshow(density_mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
fig.colorbar(im, ax=ax, label="Attribute presence (%)")
for i in range(len(ds_keys)):
    for j in range(len(ATTR_GROUPS)):
        v = density_mat[i, j]
        ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color="#fff" if v > 55 else "#202124")
ax.set_xticks(np.arange(len(ATTR_GROUPS)))
ax.set_xticklabels(list(ATTR_GROUPS.keys()))
ax.set_yticks(np.arange(len(ds_keys)))
ax.set_yticklabels(ds_labels)
ax.set_title("GCL Attribute Vocabulary Density (%)")
fig.tight_layout()
plt.show()
"""
        ),
        new_markdown_cell("## 2. 768D 임베딩 도메인 갭 측정"),
        new_code_cell(
            """emb_map = {PUBLIC_DATASETS[k]["label"]: pub_emb_npz[k].astype(np.float32) for k in PUBLIC_DATASETS}
gap = domain_gap_metrics(emb_map)
names = gap["names"]
cos_mat = np.asarray(gap["centroid_cosine_distance"])
fig, ax = plt.subplots(figsize=(6.2, 5.0))
im = ax.imshow(cos_mat, cmap="magma_r", vmin=0, vmax=max(0.25, float(cos_mat.max())))
fig.colorbar(im, ax=ax, label="Centroid Cosine Distance (1 - cos)")
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{cos_mat[i, j]:.3f}", ha="center", va="center", color="#fff" if cos_mat[i, j] > 0.12 else "#202124")
ax.set_xticks(np.arange(len(names)))
ax.set_xticklabels(names, rotation=20, ha="right")
ax.set_yticks(np.arange(len(names)))
ax.set_yticklabels(names)
ax.set_title("FashionSigLIP 768D Domain Centroid Cosine Distance")
fig.tight_layout()
plt.show()
"""
        ),
    ]
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    )
    nbformat.write(nb, nb_path)
    return nb_path


def execute_and_export(nb_path: Path, html_path: Path) -> None:
    """Execute the notebook in-place with Jupyter nbconvert and export an HTML report."""
    subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=300", str(nb_path)],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "--no-input", str(nb_path), "--output", html_path.name, "--output-dir", str(html_path.parent)],
        check=True,
    )


def main() -> None:
    prepare_cache(OUT_DIR)
    nb_path = build_notebook(OUT_DIR)
    execute_and_export(nb_path, OUT_DIR / "dataset_anatomy_report.html")


if __name__ == "__main__":
    main()
