"""SAM3 garment masks and pixelate-pad-6% embeddings for the mood sample.

The pixelate spec matches pixelate_p060 in the background-methods experiment:
pad 6%, 24px pixelation, dilate 7px, alpha sigma 5, minimum fill 0.08.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEG = HERE.parent / "garment_segmentation"
if str(SEG) not in sys.path:
    sys.path.insert(0, str(SEG))

from adapters import create_adapter  # noqa: E402
from adapters.base import AdapterContext  # noqa: E402
from preprocess import resolve_mask_in_box  # noqa: E402
from resolver import MetadataEncoder, score_proposals, select_with_resolver  # noqa: E402
from run_background_methods import render_variant  # noqa: E402
from run_soft_consistency import _load_sam3_index  # noqa: E402

from protocol import MASK_PROJECT_ID, MODEL_ID, MOODS, PROJECT_ID  # noqa: E402

SOURCE = ROOT / "artifacts" / "mood_axis_alignment" / PROJECT_ID
OUT = ROOT / "artifacts" / "mood_axis_alignment" / MASK_PROJECT_ID / "preprocess"
LEGACY_ROOT = ROOT / "artifacts" / "garment_segmentation" / "attribute_cluster_eval-20261007"
SAM_RUNS = (
    "sam3-mps-450-expanded",
    "sam3-mps-supp211",
    "sam3-mps-expand293-recovered",
    "sam3-mps-topup49",
    "sam3-mps-topup36",
    "sam3-mps-topup28",
    "sam3-mps-add1k-recovered",
)
PERSON_PROMPTS = ("person",)
# One category noun. SAM3 runs a forward pass per phrase, and this cohort
# mixes tops, bottoms, outerwear, and dresses. "clothing" is the frequent
# caption word that still means apparel rather than shoes, bags, or hats.
PRODUCT_PROMPTS = ("clothing",)
PERSON_FALSE_POSITIVES: tuple[str, ...] = tuple(
    x.strip() for x in os.environ.get("DATADRIFT_MASK_FP_IDS", "").split(",") if x.strip()
)
PAD_RATIO = 0.06
PIXEL_STRENGTH = 24
DILATE_PX = 7
ALPHA_SIGMA = 5.0
MIN_FILL = 0.08
RESOLVER_WEIGHTS = {"area": 0.25, "torso": 0.2, "confidence": 0.15, "metadata": 0.4}


def garment_labels() -> tuple[str, ...]:
    path = SEG / "config.preprocess.background_methods_n2k.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return tuple(payload["preprocess"]["garment_labels"]) + PERSON_PROMPTS + PRODUCT_PROMPTS


def product_key(path: str) -> tuple[str, str] | None:
    parts = Path(path).parts
    if "webp" not in parts:
        return None
    index = parts.index("webp")
    if index + 2 >= len(parts):
        return None
    return parts[index + 1], parts[index + 2]


def safe_name(item_id: str) -> str:
    return item_id.replace(":", "_")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_cohort() -> list[dict[str, Any]]:
    path = OUT / "cohort.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["items"]


def build_cohort() -> list[dict[str, Any]]:
    sample = json.loads((SOURCE / "sample.json").read_text(encoding="utf-8"))
    manifest = json.loads((SOURCE / "google" / "manifest.json").read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for index, row in enumerate(sample["items"]):
        items.append(
            {
                "item_id": f"{row['source']}:{row['product_id']}",
                "kind": "retail",
                "sample_index": index,
                "mood": "",
                "local_index": index,
                "source": row["source"],
                "product_id": row["product_id"],
                "family": row.get("family", ""),
                "crop": row.get("crop", ""),
                "image_path": row["image_path"],
                "split": "primary",
                "product": row["product_id"],
                "subtype": row.get("family") or "top",
                "category_label": row.get("family") or "top",
            }
        )
    for mood in MOODS:
        for index, row in enumerate(manifest["items"][mood]):
            items.append(
                {
                    "item_id": f"ref:{mood}:{index:02d}",
                    "kind": "reference",
                    "sample_index": None,
                    "mood": mood,
                    "local_index": index,
                    "source": "ref",
                    "product_id": f"{index:02d}",
                    "family": "",
                    "crop": "",
                    "image_path": row["image_path"],
                    "split": "primary",
                    "product": f"{mood} reference {index:02d}",
                    "subtype": "outfit",
                    "category_label": "outfit",
                }
            )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cohort.json").write_text(
        json.dumps({"items": items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return items


def legacy_index() -> dict[str, dict[str, Any]]:
    cohort_path = LEGACY_ROOT / "cohort.json"
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    keys: dict[tuple[str, str], list[str]] = {}
    for row in cohort["items"]:
        key = product_key(str(row.get("image_path") or ""))
        if key is None:
            continue
        keys.setdefault(key, []).append(str(row["item_id"]))
    bank = _load_sam3_index(
        LEGACY_ROOT / "pipeline" / "sam3",
        list(SAM_RUNS),
        box_model="sam3",
        box_resolver="combined",
        mask_model="sam3",
    )
    found: dict[str, dict[str, Any]] = {}
    for key, legacy_ids in keys.items():
        for legacy_id in legacy_ids:
            if legacy_id in bank:
                found[f"{key[0]}:{key[1]}"] = {"legacy_item_id": legacy_id, **bank[legacy_id]}
                break
    return found


def seed_reused(items: list[dict[str, Any]]) -> int:
    proposals_path = OUT / "sam" / "proposals.jsonl"
    assignments_path = OUT / "sam" / "assignments.jsonl"
    done = {row["item_id"] for row in read_jsonl(proposals_path)}
    if done:
        return sum(1 for row in read_jsonl(proposals_path) if row.get("origin") == "reused")
    reused = legacy_index()
    kept = 0
    for item in items:
        hit = reused.get(item["item_id"])
        if hit is None:
            continue
        append_jsonl(
            proposals_path,
            {
                "item_id": item["item_id"],
                "origin": "reused",
                "legacy_item_id": hit["legacy_item_id"],
                "proposals": hit["proposals"],
            },
        )
        append_jsonl(
            assignments_path,
            {
                "item_id": item["item_id"],
                "origin": "reused",
                "legacy_item_id": hit["legacy_item_id"],
                "selected": hit["selected"],
                "box_xyxy": hit["box_xyxy"],
                "proposal_count": len(hit["proposals"]),
            },
        )
        kept += 1
    print(f"reused sam3 masks {kept}", flush=True)
    return kept


def person_usable(proposals: list[dict[str, Any]], image_path: str, labels: tuple[str, ...]) -> bool:
    if not proposals or not Path(image_path).is_file():
        return False
    best = max(proposals, key=lambda row: float(row.get("area_ratio") or 0.0))
    box = best.get("box_xyxy")
    if not box:
        return False
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        resolved = resolve_mask_in_box(
            height=rgb.size[1],
            width=rgb.size[0],
            box_xyxy=box,
            proposals=proposals,
            combined_selected=best,
            garment_labels=labels,
            min_mask_fill=MIN_FILL,
        )
    return resolved["source"] != "box_fallback"


def infer_rows(
    adapter,
    items: list[dict[str, Any]],
    prompts: tuple[str, ...],
    dest: Path,
    origin: str,
    *,
    mark_usable: bool,
    labels: tuple[str, ...],
) -> None:
    adapter.prompt_list = list(prompts)
    context = AdapterContext(
        prompts=list(prompts),
        box_threshold=0.25,
        text_threshold=0.25,
        mask_threshold=0.5,
        max_proposals=12,
        family="tops",
    )
    done = {row["item_id"] for row in read_jsonl(dest)}
    pending = [item for item in items if item["item_id"] not in done]
    print(f"{origin} pending {len(pending)}", flush=True)
    for index, item in enumerate(pending, 1):
        failed = False
        error = ""
        proposals: list[dict[str, Any]] = []
        try:
            with Image.open(item["image_path"]) as image:
                proposals = adapter.infer(image.convert("RGB"), context)
        except Exception as exc:
            failed = True
            error = f"{type(exc).__name__}: {exc}"
        usable = False if failed else person_usable(proposals, item["image_path"], labels) if mark_usable else bool(proposals)
        append_jsonl(
            dest,
            {
                "item_id": item["item_id"],
                "origin": origin,
                "prompts": list(prompts),
                "proposals": proposals,
                "usable": usable,
                "failed": failed,
                "error": error,
            },
        )
        if index % 10 == 0 or index == len(pending):
            print(f"{origin} {index}/{len(pending)} {item['item_id']} proposals={len(proposals)} usable={usable}", flush=True)


def infer_missing(items: list[dict[str, Any]]) -> None:
    labels = garment_labels()
    person_path = OUT / "sam" / "person_proposals.jsonl"
    product_path = OUT / "sam" / "proposals.jsonl"
    adapter = create_adapter(
        "sam3",
        requested_device="auto",
        checkpoints={"sam3": {"model_id": "facebook/sam3", "prompts": list(PERSON_PROMPTS)}},
        download_weights=False,
    )
    if not adapter.available():
        raise SystemExit("sam3 adapter is not importable")
    adapter.load()
    print(f"sam3 device {adapter.device}", flush=True)
    infer_rows(adapter, items, PERSON_PROMPTS, person_path, "person", mark_usable=True, labels=labels)
    person = {row["item_id"]: row for row in read_jsonl(person_path)}
    product_done = {row["item_id"] for row in read_jsonl(product_path)}
    false_positive = set(PERSON_FALSE_POSITIVES)
    fallback = [
        item
        for item in items
        if item["item_id"] not in product_done
        and (
            item["item_id"] in false_positive
            or not (person.get(item["item_id"]) or {}).get("usable")
        )
    ]
    kept = len(product_done)
    print(
        f"product cache kept {kept}; product fallback {len(fallback)}; prompts {list(PRODUCT_PROMPTS)}",
        flush=True,
    )
    infer_rows(adapter, fallback, PRODUCT_PROMPTS, product_path, "product", mark_usable=False, labels=labels)
    del adapter
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def chosen_source(item_id: str, person: dict[str, dict[str, Any]], product: dict[str, dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    product_row = product.get(item_id) or {}
    if item_id in PERSON_FALSE_POSITIVES:
        return str(product_row.get("origin") or "product"), product_row.get("proposals") or []
    person_row = person.get(item_id) or {}
    if person_row.get("usable"):
        return "person", person_row.get("proposals") or []
    return str(product_row.get("origin") or "product"), product_row.get("proposals") or []


def select_missing(items: list[dict[str, Any]]) -> None:
    person = {row["item_id"]: row for row in read_jsonl(OUT / "sam" / "person_proposals.jsonl")}
    product = {row["item_id"]: row for row in read_jsonl(OUT / "sam" / "proposals.jsonl")}
    assignments_path = OUT / "sam" / "assignments.jsonl"
    existing = {row["item_id"]: row for row in read_jsonl(assignments_path)}
    pending = []
    for item in items:
        origin, _proposals = chosen_source(item["item_id"], person, product)
        current = existing.get(item["item_id"])
        if current and current.get("origin") == origin and current.get("selected"):
            continue
        pending.append(item)
    print(f"select pending {len(pending)}", flush=True)
    if not pending:
        return
    encoder = MetadataEncoder(MODEL_ID, "auto")
    encoder.load()
    for index, item in enumerate(pending, 1):
        origin, proposal_rows = chosen_source(item["item_id"], person, product)
        selected = None
        if proposal_rows and Path(item["image_path"]).is_file():
            with Image.open(item["image_path"]) as image:
                rgb = image.convert("RGB")
                scored = score_proposals(item, rgb, proposal_rows, encoder=encoder, weights=RESOLVER_WEIGHTS)
                selected = select_with_resolver(scored, "combined")
        append_jsonl(
            assignments_path,
            {
                "item_id": item["item_id"],
                "origin": origin,
                "selected": selected,
                "box_xyxy": None if selected is None else selected.get("box_xyxy"),
                "proposal_count": len(proposal_rows),
            },
        )
        if index % 50 == 0 or index == len(pending):
            print(f"select {index}/{len(pending)}", flush=True)


def render_and_embed(items: list[dict[str, Any]]) -> None:
    status_path = OUT / "mask_status.json"
    retail_path = OUT / "retail_embeddings.npy"
    google_path = OUT / "google_embeddings.npy"
    if status_path.exists() and retail_path.exists() and google_path.exists():
        print("embeddings already present", flush=True)
        return
    labels = garment_labels()
    person = {row["item_id"]: row for row in read_jsonl(OUT / "sam" / "person_proposals.jsonl")}
    product = {row["item_id"]: row for row in read_jsonl(OUT / "sam" / "proposals.jsonl")}
    proposals = {item_id: chosen_source(item_id, person, product)[1] for item_id in {row["item_id"] for row in items}}
    assignments = {row["item_id"]: row for row in read_jsonl(OUT / "sam" / "assignments.jsonl")}
    rendered_dir = OUT / "rendered"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    status: list[dict[str, Any]] = []
    image_ids: list[str] = []
    for item in items:
        assignment = assignments.get(item["item_id"]) or {}
        selected = assignment.get("selected")
        box = assignment.get("box_xyxy")
        record = {
            "item_id": item["item_id"],
            "kind": item["kind"],
            "mood": item.get("mood") or "",
            "sample_index": item.get("sample_index"),
            "local_index": item.get("local_index"),
            "origin": assignment.get("origin", ""),
            "status": "fail",
            "reason": "",
            "source": "",
            "rendered": "",
        }
        if not selected or not box or not Path(item["image_path"]).is_file():
            record["reason"] = "missing_box"
            status.append(record)
            continue
        with Image.open(item["image_path"]) as image:
            rgb = image.convert("RGB")
            resolved = resolve_mask_in_box(
                height=rgb.size[1],
                width=rgb.size[0],
                box_xyxy=box,
                proposals=proposals.get(item["item_id"]) or [],
                combined_selected=selected,
                garment_labels=labels,
                min_mask_fill=MIN_FILL,
            )
            record["source"] = resolved["source"]
            if resolved["source"] == "box_fallback":
                record["reason"] = "below_min_fill"
                status.append(record)
                continue
            rendered = render_variant(
                rgb,
                box_xyxy=box,
                proposals=proposals.get(item["item_id"]) or [],
                selected=selected,
                method="pixelate",
                pad_ratio=PAD_RATIO,
                strength=PIXEL_STRENGTH,
                dilate_px=DILATE_PX,
                alpha_sigma=ALPHA_SIGMA,
                garment_labels=labels,
                min_fill=MIN_FILL,
            )
        dest = rendered_dir / f"{safe_name(item['item_id'])}.jpg"
        rendered.save(dest, format="JPEG", quality=90)
        record["status"] = "ok"
        record["rendered"] = str(dest)
        status.append(record)
        image_ids.append(item["item_id"])
        if len(image_ids) % 100 == 0:
            print(f"rendered {len(image_ids)}", flush=True)

    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = [row for row in status if row["status"] == "ok"]
    print(f"mask ok {len(ok)} / {len(status)}", flush=True)
    if not image_ids:
        raise SystemExit("no masked images to embed")
    vectors = embed_images([rendered_dir / f"{safe_name(item_id)}.jpg" for item_id in image_ids])
    by_id = {item_id: vectors[index] for index, item_id in enumerate(image_ids)}
    retail_ids = [row["item_id"] for row in ok if row["kind"] == "retail"]
    google_ids = [row["item_id"] for row in ok if row["kind"] == "reference"]
    np.save(retail_path, np.stack([by_id[item_id] for item_id in retail_ids]).astype(np.float32))
    np.save(google_path, np.stack([by_id[item_id] for item_id in google_ids]).astype(np.float32))
    (OUT / "retail_ids.json").write_text(json.dumps(retail_ids), encoding="utf-8")
    (OUT / "google_ids.json").write_text(json.dumps(google_ids), encoding="utf-8")
    print(f"embedded retail {len(retail_ids)} google {len(google_ids)}", flush=True)


def embed_images(paths: list[Path]) -> np.ndarray:
    import torch

    attr = HERE.parent / "attribute_embedding"
    if str(attr) not in sys.path:
        sys.path.insert(0, str(attr))
    from representations import l2_normalize, load_model

    model, preprocess, _tokenizer, device = load_model(MODEL_ID, "auto")
    rows: list[np.ndarray] = []
    batch_size = 8
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as image:
                batch.append(preprocess(image.convert("RGB")))
        tensors = torch.stack(batch).to(device)
        with torch.inference_mode():
            encoded = model.encode_image(tensors, normalize=True)
        rows.append(encoded.detach().float().cpu().numpy())
        print(f"embed {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    return l2_normalize(np.concatenate(rows, axis=0).astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "infer", "select", "render", "all"), default="all")
    args = parser.parse_args()
    items = build_cohort()
    print(f"cohort {len(items)}", flush=True)
    if args.stage in {"prepare", "all"}:
        seed_reused(items)
    if args.stage in {"infer", "all"}:
        infer_missing(items)
    if args.stage in {"select", "all"}:
        select_missing(items)
    if args.stage in {"render", "all"}:
        render_and_embed(items)


if __name__ == "__main__":
    main()
