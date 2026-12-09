"""Run the frozen five-mood alignment experiment."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RANKING = HERE.parent / "attribute_conditioned_ranking"
if str(RANKING) not in sys.path:
    sys.path.insert(1, str(RANKING))

from cohort import apparel_catalog, attach_crops, draw_sample, load_embeddings, write_sample  # noqa: E402
from geometry import (  # noqa: E402
    control_scores,
    explained_share,
    leave_one_out,
    mood_subspace_basis,
    project_coordinates,
    variance_account,
)
from google_ref import collect_from_seed, load_or_embed  # noqa: E402
from controls import l2_normalize  # noqa: E402
from protocol import (  # noqa: E402
    DATE,
    GOOGLE_MIN_PER_QUERY,
    GOOGLE_QUERIES,
    LOO_MIN_ACCURACY,
    MIX_ALPHAS,
    MODEL_ID,
    MOODS,
    MOOD_KO,
    OPPOSING_PAIRS,
    PRIMARY_RANK,
    PROJECT_ID,
    PROMPTS,
    SEED,
    SVD_RANKS,
)
from plots import write_alignment_plots  # noqa: E402
from report import (  # noqa: E402
    confusion_from_scores,
    cross_matrix,
    diagonal_report,
    eta_squared,
    append_reference_images,
    gallery_picks,
    opposing_correlations,
    write_gallery_images,
    write_report,
)
from text_encode import encode_prompt_groups  # noqa: E402


def project_dir() -> Path:
    path = ROOT / "artifacts" / "mood_axis_alignment" / PROJECT_ID
    path.mkdir(parents=True, exist_ok=True)
    return path


def encode_prompts(cache: Path) -> dict[str, np.ndarray]:
    from protocol import PROMPTS

    if cache.exists():
        stored = np.load(cache)
        return {mood: stored[mood].astype(np.float32) for mood in MOODS}
    encoded = encode_prompt_groups(PROMPTS, model_id=MODEL_ID)
    np.savez_compressed(cache, **encoded)
    return encoded


def score_sample(images: np.ndarray, encoded: dict[str, np.ndarray], out: Path | None = None) -> dict[str, np.ndarray]:
    saved = control_scores(images, encoded)
    if out is not None:
        np.savez_compressed(out, **saved)
    return saved


def tail_gap(scores: np.ndarray, k: int = 12) -> list[float]:
    gaps = []
    for col in range(scores.shape[1]):
        column = scores[:, col]
        order = np.argsort(column)
        gaps.append(float(column[order[-k:]].mean() - column[order[:k]].mean()))
    return gaps


def opposing_mean(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return float(np.mean([row["pearson"] for row in rows]))


def arm_metrics(name: str, retail: np.ndarray, reference: np.ndarray, counts: list[int]) -> dict:
    """Compare one score matrix with the sentence-mean baseline later."""
    cross = cross_matrix(reference, counts) if reference.size else np.zeros((len(MOODS), len(MOODS)), np.float32)
    diagonal = diagonal_report(cross)
    confusion = confusion_from_scores(reference, counts) if reference.size else [[0] * len(MOODS) for _ in MOODS]
    gaps = tail_gap(retail)
    gap = float(np.mean(gaps))
    return {
        "name": name,
        "opposing_mean": opposing_mean(opposing_correlations(retail)),
        "tail_gap": gap,
        "diagonal_hits": int(diagonal["hits"]),
        "confusion_diagonal": int(sum(confusion[i][i] for i in range(len(MOODS)))),
        "cross": cross.tolist(),
        "confusion": confusion,
        "diagonal": diagonal,
    }


def save_protocol(path: Path) -> None:
    payload = {
        "date": DATE,
        "seed": SEED,
        "ranks": list(SVD_RANKS),
        "primary_rank": PRIMARY_RANK,
        "mix_alphas": list(MIX_ALPHAS),
        "primary": f"project_r{PRIMARY_RANK:02d}",
        "loo_method": "centroid_cosine",
        "model_id": MODEL_ID,
        "moods": list(MOODS),
        "queries": GOOGLE_QUERIES,
        "opposing_pairs": [list(pair) for pair in OPPOSING_PAIRS],
        "prompts": PROMPTS,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_bases(encoded: dict[str, np.ndarray], path: Path) -> None:
    arrays: dict[str, np.ndarray] = {}
    for rank in SVD_RANKS:
        arrays[f"mood_r{rank:02d}"] = mood_subspace_basis(encoded, rank)
        arrays[f"share_r{rank:02d}"] = explained_share(encoded, rank)
    np.savez_compressed(path, **arrays)


def google_tail_reference(images: np.ndarray, reference: np.ndarray, counts: list[int], scores: np.ndarray) -> list[dict]:
    """Cosine of the retail top and bottom tails to each Google query centroid."""
    rows = []
    cursor = 0
    for index, mood in enumerate(MOODS):
        block = reference[cursor : cursor + counts[index]]
        cursor += counts[index]
        if block.shape[0] == 0:
            rows.append({"mood": mood, "n": 0, "top": None, "bottom": None})
            continue
        centroid = l2_normalize(block.mean(axis=0))
        order = np.argsort(-scores[:, index])
        top = l2_normalize(images[order[:12]].mean(axis=0))
        bottom = l2_normalize(images[order[-12:]].mean(axis=0))
        rows.append(
            {
                "mood": mood,
                "n": int(block.shape[0]),
                "top": float(top @ centroid),
                "bottom": float(bottom @ centroid),
            }
        )
    return rows


def misalignment_notes(diagonal: dict, confusion: list[list[int]]) -> list[str]:
    notes = []
    for row in diagonal["rows"]:
        if row["aligned"]:
            continue
        query = row["query"]
        winner = row["winner"]
        notes.append(
            f"{MOOD_KO[query]} 질의 평균은 {MOOD_KO[winner]} 축이 더 높다. "
            f"자기 축 {row['own']:.3f}, {MOOD_KO[winner]} {row['winner_score']:.3f}."
        )
    for row, mood in enumerate(MOODS):
        total = sum(confusion[row])
        if total == 0:
            notes.append(f"{MOOD_KO[mood]} 구글 참조가 비어 표본 부족이다.")
            continue
        own = confusion[row][row]
        if own < total / 2:
            other = max(range(len(MOODS)), key=lambda col: confusion[row][col])
            notes.append(
                f"{MOOD_KO[mood]} 사진 {total}장 중 {own}장만 자기 축이 최대다. "
                f"가장 많이 겹친 축은 {MOOD_KO[MOODS[other]]} ({confusion[row][other]}장)."
            )
    if not notes:
        notes.append("다섯 질의 모두 자기 축 평균이 같은 행에서 가장 높다.")
    return notes


def main() -> None:
    out = project_dir()
    save_protocol(out / "protocol.json")
    encoded = encode_prompts(out / "prompt_embeddings.npz")
    save_bases(encoded, out / "bases.npz")
    loo = leave_one_out(encoded)
    (out / "loo.json").write_text(json.dumps(loo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"loo {loo['method']} {loo['accuracy']:.3f}", flush=True)
    if loo["accuracy"] < LOO_MIN_ACCURACY:
        raise SystemExit(
            f"leave-one-out {loo['accuracy']:.3f} is below {LOO_MIN_ACCURACY}; image projection stopped"
        )

    sample_path = out / "sample.json"
    if sample_path.exists():
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        sample = payload["items"]
        catalog_n = int(payload["catalog_n"])
    else:
        catalog = apparel_catalog()
        catalog_n = len(catalog)
        sample = attach_crops(draw_sample(catalog))
        write_sample(sample_path, catalog_n, sample)
    print(f"sample {len(sample)} from {catalog_n}", flush=True)

    image_cache = out / "sample_embeddings.npy"
    if image_cache.exists():
        images = np.load(image_cache).astype(np.float32)
    else:
        images = load_embeddings(sample)
        np.save(image_cache, images)

    score_path = out / "scores.npz"
    scores = score_sample(images, encoded, score_path)
    google_root = out / "google"
    manifest_path = google_root / "manifest.json"
    seed_path = google_root / "seed.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        groups = manifest["items"]
    elif seed_path.exists():
        seed = json.loads(seed_path.read_text(encoding="utf-8"))
        groups = collect_from_seed(google_root, seed)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        raise SystemExit(f"missing Google result seed at {seed_path}")
    counts = [len(groups[mood]) for mood in MOODS]
    print("google counts", dict(zip(MOODS, counts)), flush=True)
    for mood, count in zip(MOODS, counts):
        if count < GOOGLE_MIN_PER_QUERY:
            print(f"google {mood} below {GOOGLE_MIN_PER_QUERY}: {count}", flush=True)

    reference = load_or_embed(google_root, groups)
    if reference.shape[0] != sum(counts):
        reference = load_or_embed(google_root, groups)
    ref_scores = score_sample(reference, encoded)
    np.savez_compressed(google_root / "reference_scores.npz", **ref_scores)

    primary_name = f"project_r{PRIMARY_RANK:02d}"
    baseline = arm_metrics("baseline", scores["baseline"], ref_scores["baseline"], counts)
    arms = []
    for name in scores:
        arm = arm_metrics(name, scores[name], ref_scores[name], counts)
        if name != "baseline":
            arm["beats_baseline"] = bool(
                arm["opposing_mean"] < baseline["opposing_mean"]
                and arm["diagonal_hits"] >= baseline["diagonal_hits"]
            )
        arms.append(arm)
    chosen = next(arm for arm in arms if arm["name"] == primary_name)
    reported = scores[primary_name]
    notes = misalignment_notes(chosen["diagonal"], chosen["confusion"])
    share = explained_share(encoded, PRIMARY_RANK)
    notes.insert(
        0,
        f"보고 점수는 다섯 무드를 한 공간에 모은 랭크 {PRIMARY_RANK} 투영이다. "
        f"이 방향들이 문장 분산의 {float(share.sum()) * 100:.1f}%를 담는다.",
    )
    tail_reference = google_tail_reference(images, reference, counts, reported)
    gaps = tail_gap(reported)

    families = [row["family"] for row in sample]
    crops = [row.get("crop", "") for row in sample]
    eta_family = {mood: eta_squared(reported[:, i], families) for i, mood in enumerate(MOODS)}
    eta_crop = {mood: eta_squared(reported[:, i], crops) for i, mood in enumerate(MOODS)}
    baseline_scores = scores["baseline"]
    eta_family_baseline = {mood: eta_squared(baseline_scores[:, i], families) for i, mood in enumerate(MOODS)}
    eta_crop_baseline = {mood: eta_squared(baseline_scores[:, i], crops) for i, mood in enumerate(MOODS)}
    public_arms = []
    for arm in arms:
        public_arms.append(
            {
                "name": arm["name"],
                "opposing_mean": arm["opposing_mean"],
                "tail_gap": arm["tail_gap"],
                "diagonal_hits": arm["diagonal_hits"],
                "confusion_diagonal": arm["confusion_diagonal"],
                "beats_baseline": bool(arm.get("beats_baseline", False)),
            }
        )
    summary = {
        "date": DATE,
        "seed": SEED,
        "catalog_n": catalog_n,
        "sample_n": len(sample),
        "ranks": list(SVD_RANKS),
        "primary": primary_name,
        "loo": loo,
        "queries": GOOGLE_QUERIES,
        "google_counts": {mood: len(groups[mood]) for mood in MOODS},
        "google_fetched_at": manifest.get("fetched_at"),
        "cross": chosen["cross"],
        "confusion": chosen["confusion"],
        "diagonal": chosen["diagonal"],
        "notes": notes,
        "opposing": opposing_correlations(reported),
        "eta_family": eta_family,
        "eta_crop": eta_crop,
        "eta_family_baseline": eta_family_baseline,
        "eta_crop_baseline": eta_crop_baseline,
        "subspace_share": [float(value) for value in share],
        "variance": variance_account(encoded),
        "score_mean": {mood: float(reported[:, i].mean()) for i, mood in enumerate(MOODS)},
        "score_std": {mood: float(reported[:, i].std()) for i, mood in enumerate(MOODS)},
        "score_p05": {mood: float(np.quantile(reported[:, i], 0.05)) for i, mood in enumerate(MOODS)},
        "score_p95": {mood: float(np.quantile(reported[:, i], 0.95)) for i, mood in enumerate(MOODS)},
        "tail_gap": {mood: gaps[i] for i, mood in enumerate(MOODS)},
        "baseline_tail_gap": {mood: tail_gap(scores["baseline"])[i] for i, mood in enumerate(MOODS)},
        "baseline_opposing_mean": baseline["opposing_mean"],
        "primary_opposing_mean": chosen["opposing_mean"],
        "baseline_cross": baseline["cross"],
        "baseline_diagonal_hits": baseline["diagonal_hits"],
        "adopt_subspace": True,
        "arms": public_arms,
        "google_tail": tail_reference,
        "family_counts": dict(Counter(families)),
        "crop_counts": dict(Counter(crops)),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    picks = gallery_picks(reported)
    gallery = write_gallery_images(sample, picks, out / "thumbs")
    gallery = append_reference_images(gallery, groups, out / "thumbs")
    basis = mood_subspace_basis(encoded, PRIMARY_RANK)
    plot_paths = write_alignment_plots(
        reported,
        ref_scores[primary_name],
        counts,
        out / "plots",
        retail_xy=project_coordinates(images, basis)[:, :2],
        google_xy=project_coordinates(reference, basis)[:, :2],
    )
    for name in ("blind.html", "blind_key.json"):
        stale = out / name
        if stale.exists():
            stale.unlink()
    write_report(out / "report.html", summary=summary, gallery=gallery, plots=plot_paths)
    print(f"wrote {out / 'report.html'}", flush=True)
    print(
        "reported",
        chosen["name"],
        "diagonal",
        chosen["diagonal"]["hits"],
        "/",
        chosen["diagonal"]["n"],
        "share",
        round(float(share.sum()), 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
