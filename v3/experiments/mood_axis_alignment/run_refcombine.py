"""Combine the text mood basis with a held-out Google reference basis."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RANKING = HERE.parent / "attribute_conditioned_ranking"
if str(RANKING) not in sys.path:
    sys.path.insert(1, str(RANKING))

from controls import data_centroid_basis  # noqa: E402
from geometry import (  # noqa: E402
    centroid_capture,
    combine_projector_basis,
    cosine_in_basis,
    mood_subspace_basis,
    principal_angles,
    project_coordinates,
    reference_split,
)
from plots import write_alignment_plots  # noqa: E402
from protocol import DATE, MOODS, PRIMARY_RANK, PROJECT_ID, REF_PROJECT_ID, REF_TRAIN_N, SEED  # noqa: E402
from report import (  # noqa: E402
    append_reference_images,
    confusion_from_scores,
    cross_matrix,
    diagonal_report,
    gallery_picks,
    write_gallery_images,
    write_refcombine_report,
)
from run_experiment import encode_prompts  # noqa: E402
from run_mask_experiment import PREPROCESS, SOURCE, _load_inputs  # noqa: E402

ROOT = HERE.parents[1]
OUT = ROOT / "artifacts" / "mood_axis_alignment" / REF_PROJECT_ID


def _restoration(basis_name: str, centroid_name: str, images: np.ndarray, centroids: np.ndarray, basis: np.ndarray, counts: list[int]) -> dict:
    scores = cosine_in_basis(images, centroids, basis)
    cross = cross_matrix(scores, counts)
    diagonal = diagonal_report(cross)
    confusion = confusion_from_scores(scores, counts)
    return {
        "basis": basis_name,
        "centroid": centroid_name,
        "diagonal_hits": int(diagonal["hits"]),
        "photo_hits": int(sum(confusion[index][index] for index in range(len(MOODS)))),
        "cross": cross.tolist(),
    }


def _agreement(text_scores: np.ndarray, reference_scores: np.ndarray, basis_name: str) -> dict:
    text_axis = text_scores.argmax(axis=1)
    reference_axis = reference_scores.argmax(axis=1)
    matrix = np.zeros((len(MOODS), len(MOODS)), dtype=np.int32)
    for left, right in zip(text_axis, reference_axis):
        matrix[int(left), int(right)] += 1
    return {
        "basis": basis_name,
        "hits": int((text_axis == reference_axis).sum()),
        "matrix": matrix.tolist(),
    }


def _holdout(reference: np.ndarray, groups: dict[str, list[dict]], splits: dict) -> tuple[np.ndarray, list[int]]:
    rows: list[int] = []
    counts: list[int] = []
    cursor = 0
    for mood in MOODS:
        chosen = [cursor + index for index in splits[mood]["holdout"]]
        rows.extend(chosen)
        counts.append(len(chosen))
        cursor += len(groups[mood])
    return reference[rows], counts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    retail, groups, images, reference, _extra = _load_inputs()
    counts = [len(groups[mood]) for mood in MOODS]
    splits = reference_split(counts, train_n=REF_TRAIN_N, seed=SEED)
    for mood in MOODS:
        if set(splits[mood]["train"]) & set(splits[mood]["holdout"]):
            raise SystemExit(f"{mood} train and holdout overlap")
    split_payload = {}
    cursor = 0
    labels = []
    train_mask = np.zeros(reference.shape[0], dtype=bool)
    train_centroids = []
    for mood in MOODS:
        block = reference[cursor : cursor + counts[MOODS.index(mood)]]
        train = splits[mood]["train"]
        holdout = splits[mood]["holdout"]
        train_mask[np.array(train, dtype=int) + cursor] = True
        labels.extend([mood] * counts[MOODS.index(mood)])
        train_centroids.append(block[train].mean(axis=0))
        split_payload[mood] = {
            "train_local": [int(groups[mood][index]["local_index"]) for index in train],
            "holdout_local": [int(groups[mood][index]["local_index"]) for index in holdout],
        }
        cursor += counts[MOODS.index(mood)]
    (OUT / "split.json").write_text(json.dumps(split_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    prompt_cache = OUT / "prompt_embeddings.npz"
    source_prompts = SOURCE / "prompt_embeddings.npz"
    if not prompt_cache.exists():
        shutil.copyfile(source_prompts, prompt_cache)
    encoded = encode_prompts(prompt_cache)
    text_basis = mood_subspace_basis(encoded, PRIMARY_RANK)
    reference_basis = data_centroid_basis(
        reference,
        np.array(labels),
        train_mask,
        list(MOODS),
        PRIMARY_RANK,
        min_count=8,
    )
    combined = combine_projector_basis(text_basis, reference_basis, PRIMARY_RANK)
    np.savez_compressed(
        OUT / "bases.npz",
        text_r04=text_basis,
        reference_r04=reference_basis,
        combined_r04=combined,
    )
    text_centroids = np.stack([encoded[mood].mean(axis=0) for mood in MOODS], axis=0)
    google_centroids = np.stack(train_centroids, axis=0)
    hold_images, hold_counts = _holdout(reference, groups, splits)
    bases = (("텍스트", text_basis), ("결합", combined))
    centroids = (("문장 평균", text_centroids), ("참조 구축", google_centroids))
    restoration = [
        _restoration(basis_name, centroid_name, hold_images, centroid_rows, basis, hold_counts)
        for basis_name, basis in bases
        for centroid_name, centroid_rows in centroids
    ]
    agreement = []
    retail_text_combined = None
    hold_text_combined = None
    for basis_name, basis in bases:
        text_scores = cosine_in_basis(images, text_centroids, basis)
        reference_scores = cosine_in_basis(images, google_centroids, basis)
        block = _agreement(text_scores, reference_scores, basis_name)
        agreement.append(block)
        if basis_name == "결합":
            retail_text_combined = text_scores
            hold_text_combined = cosine_in_basis(hold_images, text_centroids, basis)
    angles = principal_angles(text_basis, reference_basis)
    summary = {
        "date": DATE,
        "seed": SEED,
        "sample_n": len(retail),
        "train_n": int(sum(len(splits[mood]["train"]) for mood in MOODS)),
        "holdout_n": int(sum(hold_counts)),
        "centroid_capture": centroid_capture(google_centroids, text_basis),
        "principal_angles": [float(value) for value in angles],
        "restoration": restoration,
        "agreement": agreement,
        "preprocess": str(PREPROCESS),
        "source_project": PROJECT_ID,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    hold_groups = {mood: [groups[mood][index] for index in splits[mood]["holdout"]] for mood in MOODS}
    train_groups = {mood: [groups[mood][index] for index in splits[mood]["train"]] for mood in MOODS}
    picks = gallery_picks(retail_text_combined)
    gallery = write_gallery_images(retail, picks, OUT / "thumbs")
    gallery = append_reference_images(gallery, hold_groups, OUT / "thumbs", band="ref")
    gallery = append_reference_images(gallery, train_groups, OUT / "thumbs", band="train")
    plots = write_alignment_plots(
        retail_text_combined,
        hold_text_combined,
        hold_counts,
        OUT / "plots",
        retail_xy=project_coordinates(images, combined)[:, :2],
        google_xy=project_coordinates(hold_images, combined)[:, :2],
    )
    write_refcombine_report(OUT / "report.html", summary=summary, gallery=gallery, plots=plots)
    print(
        f"wrote {OUT / 'report.html'} capture {summary['centroid_capture']:.3f} "
        f"angles {[round(value, 3) for value in summary['principal_angles']]}",
        flush=True,
    )
    for row in restoration:
        print(f"restore {row['basis']} {row['centroid']} {row['diagonal_hits']}/5 photos {row['photo_hits']}", flush=True)


if __name__ == "__main__":
    main()
