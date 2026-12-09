"""Score the pixelated embeddings with the same text mood subspace."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from geometry import explained_share, leave_one_out, mood_subspace_basis, project_coordinates, variance_account
from plots import write_alignment_plots
from protocol import (
    DATE,
    GOOGLE_QUERIES,
    MASK_PROJECT_ID,
    MOODS,
    PRIMARY_RANK,
    PROJECT_ID,
    SEED,
    SVD_RANKS,
)
from report import (
    append_reference_images,
    eta_squared,
    gallery_picks,
    opposing_correlations,
    write_gallery_images,
    write_report,
)
from run_experiment import (
    arm_metrics,
    encode_prompts,
    google_tail_reference,
    misalignment_notes,
    save_bases,
    save_protocol,
    score_sample,
    tail_gap,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "artifacts" / "mood_axis_alignment" / PROJECT_ID
OUT = ROOT / "artifacts" / "mood_axis_alignment" / MASK_PROJECT_ID
PREPROCESS = OUT / "preprocess"


def _load_inputs() -> tuple[list[dict], dict[str, list[dict]], np.ndarray, np.ndarray, list[dict]]:
    cohort = json.loads((PREPROCESS / "cohort.json").read_text(encoding="utf-8"))["items"]
    by_id = {row["item_id"]: row for row in cohort}
    status = {row["item_id"]: row for row in json.loads((PREPROCESS / "mask_status.json").read_text(encoding="utf-8"))}
    retail_ids = json.loads((PREPROCESS / "retail_ids.json").read_text(encoding="utf-8"))
    google_ids = json.loads((PREPROCESS / "google_ids.json").read_text(encoding="utf-8"))
    sample_payload = json.loads((SOURCE / "sample.json").read_text(encoding="utf-8"))
    manifest = json.loads((SOURCE / "google" / "manifest.json").read_text(encoding="utf-8"))
    retail = []
    for item_id in retail_ids:
        meta = by_id[item_id]
        row = dict(sample_payload["items"][meta["sample_index"]])
        row["image_path"] = status[item_id]["rendered"]
        row["sample_index"] = meta["sample_index"]
        retail.append(row)
    groups = {mood: [] for mood in MOODS}
    google_positions = []
    for item_id in google_ids:
        meta = by_id[item_id]
        original = dict(manifest["items"][meta["mood"]][meta["local_index"]])
        original["image_path"] = status[item_id]["rendered"]
        original["local_index"] = meta["local_index"]
        groups[meta["mood"]].append(original)
        offset = sum(len(manifest["items"][mood]) for mood in MOODS if MOODS.index(mood) < MOODS.index(meta["mood"]))
        google_positions.append(offset + meta["local_index"])
    masked_retail = np.load(PREPROCESS / "retail_embeddings.npy").astype(np.float32)
    masked_google = np.load(PREPROCESS / "google_embeddings.npy").astype(np.float32)
    original_retail = np.load(SOURCE / "sample_embeddings.npy").astype(np.float32)[[row["sample_index"] for row in retail]]
    original_google = np.load(SOURCE / "google" / "embeddings.npy").astype(np.float32)[google_positions]
    return retail, groups, masked_retail, masked_google, {
        "original_retail": original_retail,
        "original_google": original_google,
        "catalog_n": sample_payload["catalog_n"],
        "manifest": manifest,
        "failed_retail": sum(1 for row in status.values() if row["kind"] == "retail" and row["status"] != "ok"),
        "failed_google": sum(1 for row in status.values() if row["kind"] == "reference" and row["status"] != "ok"),
    }


def _arm_public(name: str, retail: np.ndarray, reference: np.ndarray, counts: list[int]) -> dict:
    arm = arm_metrics(name, retail, reference, counts)
    return {
        "name": name,
        "opposing_mean": arm["opposing_mean"],
        "tail_gap": arm["tail_gap"],
        "diagonal_hits": arm["diagonal_hits"],
        "confusion_diagonal": arm["confusion_diagonal"],
        "beats_baseline": False,
        "cross": arm["cross"],
        "confusion": arm["confusion"],
        "diagonal": arm["diagonal"],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    retail, groups, images, reference, extra = _load_inputs()
    prompt_cache = OUT / "prompt_embeddings.npz"
    if not prompt_cache.exists():
        shutil.copyfile(SOURCE / "prompt_embeddings.npz", prompt_cache)
    save_protocol(OUT / "protocol.json")
    encoded = encode_prompts(prompt_cache)
    save_bases(encoded, OUT / "bases.npz")
    loo = leave_one_out(encoded)
    (OUT / "loo.json").write_text(json.dumps(loo, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = [len(groups[mood]) for mood in MOODS]
    scores = score_sample(images, encoded, OUT / "scores.npz")
    (OUT / "google").mkdir(parents=True, exist_ok=True)
    ref_scores = score_sample(reference, encoded, OUT / "google" / "reference_scores.npz")
    original_scores = score_sample(extra["original_retail"], encoded, OUT / "original_subset_scores.npz")
    original_ref = score_sample(extra["original_google"], encoded, OUT / "original_subset_reference_scores.npz")
    primary = f"project_r{PRIMARY_RANK:02d}"
    families = [row["family"] for row in retail]
    crops = [row.get("crop", "") for row in retail]
    masked_arm = _arm_public(primary, scores[primary], ref_scores[primary], counts)
    original_arm = _arm_public(primary, original_scores[primary], original_ref[primary], counts)
    paired = {
        "n_retail": len(retail),
        "n_google": int(sum(counts)),
        "failed_retail": extra["failed_retail"],
        "failed_google": extra["failed_google"],
        "original": {key: original_arm[key] for key in ("diagonal_hits", "confusion_diagonal", "opposing_mean", "tail_gap")},
        "masked": {key: masked_arm[key] for key in ("diagonal_hits", "confusion_diagonal", "opposing_mean", "tail_gap")},
        "eta_crop_original": {mood: eta_squared(original_scores[primary][:, i], crops) for i, mood in enumerate(MOODS)},
        "eta_crop_masked": {mood: eta_squared(scores[primary][:, i], crops) for i, mood in enumerate(MOODS)},
        "eta_family_original": {mood: eta_squared(original_scores[primary][:, i], families) for i, mood in enumerate(MOODS)},
        "eta_family_masked": {mood: eta_squared(scores[primary][:, i], families) for i, mood in enumerate(MOODS)},
    }
    baseline = _arm_public("baseline", scores["baseline"], ref_scores["baseline"], counts)
    arms = []
    for name in scores:
        arm = _arm_public(name, scores[name], ref_scores[name], counts)
        if name != "baseline":
            arm["beats_baseline"] = bool(
                arm["opposing_mean"] < baseline["opposing_mean"]
                and arm["diagonal_hits"] >= baseline["diagonal_hits"]
            )
        arms.append({key: arm[key] for key in ("name", "opposing_mean", "tail_gap", "diagonal_hits", "confusion_diagonal", "beats_baseline")})
    reported = scores[primary]
    notes = misalignment_notes(masked_arm["diagonal"], masked_arm["confusion"])
    share = explained_share(encoded, PRIMARY_RANK)
    notes.insert(
        0,
        f"입력은 배경을 24px로 픽셀화한 임베딩이다. 텍스트 기저는 원본 실험과 같은 문장 120개다. "
        f"랭크 {PRIMARY_RANK}가 문장 분산의 {float(share.sum()) * 100:.1f}%를 담는다.",
    )
    gaps = tail_gap(reported)
    summary = {
        "date": DATE,
        "seed": SEED,
        "catalog_n": extra["catalog_n"],
        "sample_n": len(retail),
        "ranks": list(SVD_RANKS),
        "primary": primary,
        "loo": loo,
        "queries": GOOGLE_QUERIES,
        "google_counts": {mood: len(groups[mood]) for mood in MOODS},
        "google_fetched_at": extra["manifest"].get("fetched_at"),
        "cross": masked_arm["cross"],
        "confusion": masked_arm["confusion"],
        "diagonal": masked_arm["diagonal"],
        "notes": notes,
        "opposing": opposing_correlations(reported),
        "eta_family": paired["eta_family_masked"],
        "eta_crop": paired["eta_crop_masked"],
        "eta_family_baseline": {mood: eta_squared(scores["baseline"][:, i], families) for i, mood in enumerate(MOODS)},
        "eta_crop_baseline": {mood: eta_squared(scores["baseline"][:, i], crops) for i, mood in enumerate(MOODS)},
        "subspace_share": [float(value) for value in share],
        "variance": variance_account(encoded),
        "score_mean": {mood: float(reported[:, i].mean()) for i, mood in enumerate(MOODS)},
        "score_std": {mood: float(reported[:, i].std()) for i, mood in enumerate(MOODS)},
        "score_p05": {mood: float(np.quantile(reported[:, i], 0.05)) for i, mood in enumerate(MOODS)},
        "score_p95": {mood: float(np.quantile(reported[:, i], 0.95)) for i, mood in enumerate(MOODS)},
        "tail_gap": {mood: gaps[i] for i, mood in enumerate(MOODS)},
        "baseline_tail_gap": {mood: tail_gap(scores["baseline"])[i] for i, mood in enumerate(MOODS)},
        "baseline_opposing_mean": baseline["opposing_mean"],
        "primary_opposing_mean": masked_arm["opposing_mean"],
        "baseline_cross": baseline["cross"],
        "baseline_diagonal_hits": baseline["diagonal_hits"],
        "adopt_subspace": True,
        "arms": arms,
        "google_tail": google_tail_reference(images, reference, counts, reported),
        "family_counts": dict(Counter(families)),
        "crop_counts": dict(Counter(crops)),
        "paired": paired,
        "preprocess": "pixelate pad 6% · 24px",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copyfile(SOURCE / "sample.json", OUT / "sample.json")
    picks = gallery_picks(reported)
    gallery = write_gallery_images(retail, picks, OUT / "thumbs")
    gallery = append_reference_images(gallery, groups, OUT / "thumbs")
    basis = mood_subspace_basis(encoded, PRIMARY_RANK)
    plots = write_alignment_plots(
        reported,
        ref_scores[primary],
        counts,
        OUT / "plots",
        retail_xy=project_coordinates(images, basis)[:, :2],
        google_xy=project_coordinates(reference, basis)[:, :2],
    )
    write_report(OUT / "report.html", summary=summary, gallery=gallery, plots=plots)
    print(
        f"wrote {OUT / 'report.html'} retail {len(retail)} google {sum(counts)} "
        f"diagonal {masked_arm['diagonal_hits']}/5 vs original {original_arm['diagonal_hits']}/5",
        flush=True,
    )


if __name__ == "__main__":
    main()
