"""Freeze a Google image-search reference set and embed it."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from protocol import (
    EXPANDED_QUERIES,
    EXPANDED_REF_PER_MOOD,
    GOOGLE_EDGE,
    GOOGLE_MAX_PER_QUERY,
    GOOGLE_MIN_PER_QUERY,
    GOOGLE_QUERIES,
    MODEL_ID,
    MOODS,
)

_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)
_SKIP_HOSTS = (
    "gstatic.com",
    "google.com",
    "ggpht.com",
    "googleusercontent.com/gadgets",
    "namu.wiki",
    "wikipedia.org",
    "wikimedia.org",
    "shutterstock.com",
    "istockphoto.com",
    "gettyimages.",
    "alamy.com",
    "dreamstime.com",
    "123rf.com",
    "depositphotos.com",
)


def _search_html(query: str) -> str:
    params = urllib.parse.urlencode({"q": query, "udm": "2", "hl": "ko", "gl": "kr", "pws": "0"})
    request = urllib.request.Request(
        f"https://www.google.com/search?{params}",
        headers={"User-Agent": _UA, "Accept-Language": "ko-KR,ko;q=0.9"},
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read().decode("utf-8", "replace")


def image_urls(html: str) -> list[str]:
    found = re.findall(r"https?://[^\"'\s>]+\.(?:jpg|jpeg|png|webp)", html, flags=re.IGNORECASE)
    urls: list[str] = []
    seen: set[str] = set()
    for raw in found:
        url = raw.replace("\\u003d", "=").replace("\\u0026", "&").split("&amp;")[0]
        if any(host in url for host in _SKIP_HOSTS):
            continue
        if url in seen:
            continue
        seen.add(url)
        urls.append(url)
    return urls


def _keep_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            array = np.asarray(image.resize((64, 64))).astype(np.float32)
    except Exception:
        return False
    long_side = max(width, height)
    short_side = min(width, height)
    if long_side < 200 or short_side < 160:
        return False
    aspect = width / max(height, 1)
    if aspect > 1.85 or aspect < 0.45:
        return False
    mid = 32
    horizontal = float(np.abs(array[mid] - array[mid - 1]).mean())
    vertical = float(np.abs(array[:, mid] - array[:, mid - 1]).mean())
    interior = float(np.abs(np.diff(array, axis=0)).mean())
    if interior > 0 and horizontal > interior * 2.8 and vertical > interior * 2.8:
        return False
    return True


def _download(url: str, dest: Path) -> bool:
    request = urllib.request.Request(url, headers={"User-Agent": _UA, "Referer": "https://www.google.com/"})
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            data = response.read(8_000_000)
    except Exception:
        return False
    if len(data) < 8_000:
        return False
    dest.write_bytes(data)
    if not _keep_image(dest):
        dest.unlink(missing_ok=True)
        return False
    with Image.open(dest) as image:
        image = image.convert("RGB")
        image.thumbnail((GOOGLE_EDGE, GOOGLE_EDGE))
        image.save(dest.with_suffix(".jpg"), format="JPEG", quality=90)
    if dest.suffix.lower() != ".jpg":
        dest.unlink(missing_ok=True)
    return True


def collect_query(mood: str, query: str, folder: Path) -> list[dict[str, str]]:
    folder.mkdir(parents=True, exist_ok=True)
    html_path = folder / "search.html"
    html = _search_html(query)
    html_path.write_text(html, encoding="utf-8")
    urls = image_urls(html)
    (folder / "urls.json").write_text(json.dumps(urls, ensure_ascii=False, indent=2), encoding="utf-8")
    kept: list[dict[str, str]] = []
    for index, url in enumerate(urls):
        if len(kept) >= GOOGLE_MAX_PER_QUERY:
            break
        dest = folder / f"{index:03d}.bin"
        jpg = folder / f"{index:03d}.jpg"
        if jpg.exists() and _keep_image(jpg):
            kept.append({"mood": mood, "query": query, "url": url, "image_path": str(jpg)})
            continue
        if _download(url, dest):
            saved = dest.with_suffix(".jpg")
            if saved.exists():
                kept.append({"mood": mood, "query": query, "url": url, "image_path": str(saved)})
        time.sleep(0.15)
    return kept


def collect_from_seed(root: Path, seed: dict) -> dict[str, list[dict[str, str]]]:
    """Download images already listed from a logged-out Google image results page."""
    rows_by_mood = seed["items"] if isinstance(seed.get("items"), dict) else seed
    fetched_at = seed.get("fetched_at") or time.strftime("%Y-%m-%dT%H:%M:%S%z")
    groups: dict[str, list[dict[str, str]]] = {}
    for mood in MOODS:
        folder = root / mood
        folder.mkdir(parents=True, exist_ok=True)
        kept: list[dict[str, str]] = []
        for index, row in enumerate(rows_by_mood.get(mood, [])):
            if len(kept) >= GOOGLE_MAX_PER_QUERY:
                break
            alt = row.get("alt") or ""
            if "나무위키" in alt or "위키백과" in alt:
                continue
            url = row["src"]
            dest = folder / f"{index:03d}.bin"
            jpg = folder / f"{index:03d}.jpg"
            if jpg.exists() and _keep_image(jpg):
                kept.append({"mood": mood, "query": GOOGLE_QUERIES[mood], "url": url, "alt": alt, "image_path": str(jpg)})
                continue
            if _download(url, dest):
                saved = dest.with_suffix(".jpg")
                if saved.exists():
                    kept.append(
                        {
                            "mood": mood,
                            "query": GOOGLE_QUERIES[mood],
                            "url": url,
                            "alt": alt,
                            "image_path": str(saved),
                        }
                    )
            time.sleep(0.05)
        groups[mood] = kept
    manifest = {
        "fetched_at": fetched_at,
        "queries": GOOGLE_QUERIES,
        "counts": {mood: len(rows) for mood, rows in groups.items()},
        "min_required": GOOGLE_MIN_PER_QUERY,
        "items": groups,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return groups


def load_or_embed(root: Path, groups: dict[str, list[dict[str, str]]]) -> np.ndarray:
    """Return one matrix stacked in MOODS order, plus the row slices are stored beside it."""
    cache = root / "embeddings.npy"
    counts = [len(groups[mood]) for mood in MOODS]
    if cache.exists():
        matrix = np.load(cache)
        if matrix.shape[0] == sum(counts) and matrix.shape[1] == 768:
            return matrix.astype(np.float32)
    items = [{"image_path": row["image_path"]} for mood in MOODS for row in groups[mood]]
    if not items:
        return np.zeros((0, 768), dtype=np.float32)
    import sys

    ranking = Path(__file__).resolve().parent.parent / "attribute_embedding"
    if str(ranking) not in sys.path:
        sys.path.insert(0, str(ranking))
    from representations import embed_images, load_model

    model, preprocess, _tokenizer, device = load_model(MODEL_ID, "auto")
    matrix = embed_images(items, model=model, preprocess=preprocess, device=device, batch_size=16)
    np.save(cache, matrix.astype(np.float32))
    return matrix


def _ahash_int(image: Image.Image) -> int:
    small = np.asarray(image.convert("L").resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)
    bits = (small >= float(small.mean())).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def _validate_and_normalize_image(data: bytes) -> tuple[bytes, str, int] | None:
    if len(data) < 6_000:
        return None
    try:
        with Image.open(io.BytesIO(data)) as raw_img:
            image = raw_img.convert("RGB")
            width, height = image.size
            array = np.asarray(image.resize((64, 64))).astype(np.float32)
            long_side = max(width, height)
            short_side = min(width, height)
            if long_side < 200 or short_side < 160:
                return None
            aspect = width / max(height, 1)
            if aspect > 1.85 or aspect < 0.45:
                return None
            mid = 32
            horizontal = float(np.abs(array[mid] - array[mid - 1]).mean())
            vertical = float(np.abs(array[:, mid] - array[:, mid - 1]).mean())
            interior = float(np.abs(np.diff(array, axis=0)).mean())
            if interior > 0 and horizontal > interior * 2.8 and vertical > interior * 2.8:
                return None
            image.thumbnail((GOOGLE_EDGE, GOOGLE_EDGE))
            out_buf = io.BytesIO()
            image.save(out_buf, format="JPEG", quality=90)
            jpg_bytes = out_buf.getvalue()
            sha1 = hashlib.sha1(jpg_bytes).hexdigest()
            ahash = _ahash_int(image)
            return jpg_bytes, sha1, ahash
    except Exception:
        return None


def _fetch_bing_urls(query: str, max_pages: int = 4) -> list[dict[str, str]]:
    is_ascii = all(ord(ch) < 128 for ch in query)
    mkt = "en-US" if is_ascii else "ko-KR"
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for page in range(max_pages):
        first = 1 + page * 35
        params = urllib.parse.urlencode({"q": query, "first": str(first), "count": "35", "mkt": mkt})
        req = urllib.request.Request(
            f"https://www.bing.com/images/async?{params}",
            headers={"User-Agent": _UA, "Accept-Language": "en-US,ko-KR;q=0.9"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                html = resp.read().decode("utf-8", "replace")
        except Exception:
            break
        thumbs = re.findall(r"https://tse\d+\.mm\.bing\.net/th/id/OIP\.[A-Za-z0-9_-]+", html)
        murls = re.findall(r"murl&quot;:&quot;(https?://[^&]+?)&quot;", html)
        page_added = 0
        for thumb in thumbs:
            url = thumb
            if url not in seen:
                seen.add(url)
                found.append({"url": url, "query": query, "source": "bing_cdn"})
                page_added += 1
        for murl in murls:
            if any(host in murl.lower() for host in _SKIP_HOSTS):
                continue
            if murl not in seen:
                seen.add(murl)
                found.append({"url": murl, "query": query, "source": "bing_origin"})
                page_added += 1
        if page_added == 0:
            break
        time.sleep(0.05)
    return found


def _download_bytes(url: str) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Referer": "https://www.bing.com/"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read(6_000_000)
    except Exception:
        return None


def collect_expanded_references(
    root: Path,
    seed_path: Path,
    existing_root: Path,
    target_per_mood: int = EXPANDED_REF_PER_MOOD,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, object]]:
    """Build or load a large deduplicated reference dataset (>= target_per_mood per mood)."""
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = manifest.get("items", {})
        if all(
            len(items.get(mood, [])) >= target_per_mood
            and all(Path(row["image_path"]).exists() for row in items[mood][:target_per_mood])
            for mood in MOODS
        ):
            trimmed = {mood: items[mood][:target_per_mood] for mood in MOODS}
            return trimmed, manifest.get("stats", {})

    root.mkdir(parents=True, exist_ok=True)
    seed_payload = json.loads(seed_path.read_text(encoding="utf-8"))
    seed_items = seed_payload.get("items", seed_payload)
    existing_manifest = json.loads((existing_root / "manifest.json").read_text(encoding="utf-8"))["items"]

    seen_sha1: set[str] = set()
    seen_ahashes: list[int] = []
    seen_urls: set[str] = set()
    candidates_by_mood: dict[str, int] = {}
    dedup_rejected = 0
    groups: dict[str, list[dict[str, str]]] = {}

    def _is_unique(sha1: str, ahash: int) -> bool:
        if sha1 in seen_sha1:
            return False
        for prev in seen_ahashes:
            if (ahash ^ prev).bit_count() <= 3:
                return False
        return True

    def _register(sha1: str, ahash: int) -> None:
        seen_sha1.add(sha1)
        seen_ahashes.append(ahash)

    for mood in MOODS:
        folder = root / mood
        folder.mkdir(parents=True, exist_ok=True)
        kept: list[dict[str, str]] = []

        # 1) Reuse existing verified 40 images
        for row in existing_manifest.get(mood, []):
            src_path = Path(row["image_path"])
            if not src_path.exists():
                continue
            parsed = _validate_and_normalize_image(src_path.read_bytes())
            if parsed is None:
                continue
            jpg_bytes, sha1, ahash = parsed
            url = row.get("url", "")
            if url:
                seen_urls.add(url)
            if not _is_unique(sha1, ahash):
                dedup_rejected += 1
                continue
            _register(sha1, ahash)
            dest = folder / f"{len(kept):03d}.jpg"
            dest.write_bytes(jpg_bytes)
            kept.append({"mood": mood, "query": row.get("query", GOOGLE_QUERIES[mood]), "url": url, "source": "existing_google", "image_path": str(dest)})

        # 2) Build remaining candidate pool from seed.json + Bing multi-query async pages
        pool: list[dict[str, str]] = []
        for row in seed_items.get(mood, []):
            alt = row.get("alt") or ""
            url = row.get("src") or ""
            if not url or url in seen_urls or "나무위키" in alt or "위키백과" in alt:
                continue
            if any(host in url.lower() for host in _SKIP_HOSTS):
                continue
            seen_urls.add(url)
            pool.append({"url": url, "query": GOOGLE_QUERIES[mood], "source": "seed_google"})

        for query in EXPANDED_QUERIES[mood]:
            for cand in _fetch_bing_urls(query, max_pages=4):
                url = cand["url"]
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                pool.append(cand)

        candidates_by_mood[mood] = len(kept) + len(pool)

        # 3) Download & validate concurrently in batches until target_per_mood reached
        cursor = 0
        batch_size = 48
        while len(kept) < target_per_mood and cursor < len(pool):
            batch = pool[cursor : cursor + batch_size]
            cursor += batch_size
            with ThreadPoolExecutor(max_workers=16) as executor:
                future_map = {executor.submit(_download_bytes, item["url"]): item for item in batch}
                results = []
                for future in as_completed(future_map):
                    item = future_map[future]
                    raw_bytes = future.result()
                    if raw_bytes is not None:
                        results.append((item, raw_bytes))
            for item, raw_bytes in results:
                if len(kept) >= target_per_mood:
                    break
                parsed = _validate_and_normalize_image(raw_bytes)
                if parsed is None:
                    continue
                jpg_bytes, sha1, ahash = parsed
                if not _is_unique(sha1, ahash):
                    dedup_rejected += 1
                    continue
                _register(sha1, ahash)
                dest = folder / f"{len(kept):03d}.jpg"
                dest.write_bytes(jpg_bytes)
                kept.append(
                    {
                        "mood": mood,
                        "query": item["query"],
                        "url": item["url"],
                        "source": item["source"],
                        "image_path": str(dest),
                    }
                )
        groups[mood] = kept
        print(f"[expanded_ref] {mood}: kept {len(kept)}/{target_per_mood} from {candidates_by_mood[mood]} candidates", flush=True)

    stats = {
        "candidate_urls_total": int(sum(candidates_by_mood.values())),
        "candidates_by_mood": candidates_by_mood,
        "kept_total": int(sum(len(v) for v in groups.values())),
        "dedup_rejected": int(dedup_rejected),
    }
    manifest = {
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "target_per_mood": int(target_per_mood),
        "counts": {mood: len(groups[mood]) for mood in MOODS},
        "stats": stats,
        "items": groups,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return groups, stats
