"""Draw the apparel sample and label a cheap crop heuristic."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image

from protocol import APPAREL_FAMILIES, RETAIL_ROOT, SAMPLE_N, SEED


def _remap(path: str) -> str:
    if path and os.path.exists(path):
        return path
    return path.replace("/silhouette_outliner/data/", "/silhouette_v2/data/")


def apparel_catalog(root: str = RETAIL_ROOT) -> list[dict[str, str]]:
    """One row per product. If several apparel families exist, keep the latest assignment."""
    assignments = sqlite3.connect(f"file:{root}/visual_assignments.sqlite?mode=ro", uri=True)
    placeholders = ",".join("?" for _ in APPAREL_FAMILIES)
    rows = assignments.execute(
        f"""
        SELECT source, product_id, category_family, updated_at
        FROM assignments
        WHERE category_family IN ({placeholders})
        ORDER BY updated_at DESC
        """,
        APPAREL_FAMILIES,
    ).fetchall()
    assignments.close()
    chosen: dict[tuple[str, str], str] = {}
    for source, product_id, family, _updated in rows:
        key = (str(source), str(product_id))
        if key not in chosen:
            chosen[key] = str(family)
    phash = sqlite3.connect(f"file:{root}/phash.sqlite?mode=ro", uri=True)
    catalog: list[dict[str, str]] = []
    for (source, product_id), family in chosen.items():
        rec = phash.execute(
            "SELECT webp_path, content_sha256 FROM phash WHERE source=? AND product_id=?",
            (source, product_id),
        ).fetchone()
        if rec is None:
            continue
        path = _remap(str(rec[0] or ""))
        catalog.append(
            {
                "source": source,
                "product_id": product_id,
                "family": family,
                "content_sha256": str(rec[1] or ""),
                "image_path": path,
                "image_exists": str(os.path.exists(path)),
            }
        )
    phash.close()
    catalog.sort(key=lambda row: (row["source"], row["product_id"]))
    return catalog


def draw_sample(catalog: list[dict[str, str]], n: int = SAMPLE_N, seed: int = SEED) -> list[dict[str, str]]:
    if len(catalog) < n:
        raise RuntimeError(f"apparel catalog has {len(catalog)} rows, need {n}")
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(catalog), size=n, replace=False)
    sample = [dict(catalog[int(index)]) for index in sorted(int(i) for i in picked)]
    return sample


def crop_heuristic(path: str) -> str:
    """Coarse shot type. Used as a covariate, not as a filter."""
    if not path or not os.path.exists(path):
        return "missing"
    image = Image.open(path).convert("RGB")
    array = np.asarray(image).astype(np.float32)
    height, width, _ = array.shape
    if height < 8 or width < 8:
        return "missing"
    white = float(((array[:, :, 0] > 245) & (array[:, :, 1] > 245) & (array[:, :, 2] > 245)).mean())
    background = array[:6, :6].mean(axis=(0, 1))
    distance = np.linalg.norm(array - background, axis=2)
    mask = distance > 28
    ys = np.where(mask.any(axis=1))[0]
    if len(ys) == 0:
        return "packshot_white" if white > 0.45 else "other"
    occupancy = float((ys[-1] - ys[0] + 1) / height)
    touch_top = bool(ys[0] < height * 0.08)
    touch_bottom = bool(ys[-1] > height * 0.92)
    red, green, blue = array[:, :, 0], array[:, :, 1], array[:, :, 2]
    skin = (red > 95) & (green > 40) & (blue > 20) & (red > green) & (red > blue) & ((red - green) > 15)
    skin_frac = float(skin.mean())
    if white > 0.55 and occupancy < 0.75:
        return "packshot_white"
    if touch_top and touch_bottom and occupancy > 0.85 and skin_frac > 0.01:
        return "fullframe_person"
    if skin_frac > 0.02 and occupancy > 0.7:
        return "person_partial"
    if white > 0.45:
        return "white_bg_object"
    return "other"


def attach_crops(sample: list[dict[str, str]]) -> list[dict[str, str]]:
    for row in sample:
        row["crop"] = crop_heuristic(row["image_path"])
    return sample


def load_embeddings(sample: list[dict[str, str]], root: str = RETAIL_ROOT) -> np.ndarray:
    """Load FashionSigLIP vectors stored as float16 blobs. Shape (n, 768)."""
    conn = sqlite3.connect(f"file:{root}/embeddings.sqlite?mode=ro", uri=True)
    matrix = np.zeros((len(sample), 768), dtype=np.float32)
    missing = 0
    for index, row in enumerate(sample):
        rec = conn.execute(
            """
            SELECT dim, vector FROM embeddings
            WHERE source=? AND product_id=? AND model_id=?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (row["source"], row["product_id"], "Marqo/marqo-fashionSigLIP"),
        ).fetchone()
        if rec is None:
            missing += 1
            continue
        dim = int(rec[0])
        blob = rec[1]
        if isinstance(blob, memoryview):
            blob = blob.tobytes()
        if blob.startswith(b"f32:"):
            vector = np.frombuffer(blob, dtype="<f4", offset=4, count=dim).astype(np.float32)
        else:
            vector = np.frombuffer(blob, dtype=np.float16, count=dim).astype(np.float32)
        if vector.shape[0] != 768:
            missing += 1
            continue
        matrix[index] = vector
        row["embedding_ok"] = "1"
    conn.close()
    if missing:
        raise RuntimeError(f"{missing} sample rows have no 768-d embedding")
    return matrix


def write_sample(path: Path, catalog_n: int, sample: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"catalog_n": catalog_n, "sample_n": len(sample), "items": sample}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
