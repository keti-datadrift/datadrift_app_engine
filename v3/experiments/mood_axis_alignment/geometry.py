"""One shared mood subspace, plus project, mix, and remove scores."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RANKING = HERE.parent / "attribute_conditioned_ranking"
if str(RANKING) not in sys.path:
    sys.path.insert(1, str(RANKING))

from controls import l2_normalize, mix, project, remove_subspace, subspace_basis  # noqa: E402

from protocol import MIX_ALPHAS, MOODS, OPPOSING_PAIRS, PRIMARY_RANK, SEED, SVD_RANKS  # noqa: E402


def stacked_prompts(encoded: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([encoded[mood] for mood in MOODS], axis=0).astype(np.float32)


def mood_subspace_basis(encoded: dict[str, np.ndarray], rank: int) -> np.ndarray:
    """Orthonormal directions of the pooled, grand-mean-centered mood sentences."""
    return subspace_basis(stacked_prompts(encoded), rank)


def variance_account(encoded: dict[str, np.ndarray]) -> dict[str, object]:
    """How much pooled-sentence variance, and of that the between-mood part, each rank keeps."""
    blocks = [np.asarray(encoded[mood], dtype=np.float32) for mood in MOODS]
    stacked = np.concatenate(blocks, axis=0)
    grand = stacked.mean(axis=0)
    centered_centroids = np.stack([(block - grand).mean(axis=0) for block in blocks], axis=0)
    counts = np.asarray([block.shape[0] for block in blocks], dtype=np.float64)
    between = float(np.sum(counts[:, None] * np.square(centered_centroids)))
    total = float(np.sum(np.square(stacked - grand)))
    captured: dict[str, float] = {}
    sentence_share: dict[str, list[float]] = {}
    for rank in SVD_RANKS:
        basis = mood_subspace_basis(encoded, rank)
        projected = centered_centroids @ basis @ basis.T
        captured[str(rank)] = float(np.sum(counts[:, None] * np.square(projected)) / max(between, 1e-12))
        sentence_share[str(rank)] = [float(value) for value in explained_share(encoded, rank)]
    return {
        "between_over_total": float(between / max(total, 1e-12)),
        "between_captured": captured,
        "sentence_share": sentence_share,
    }


def explained_share(encoded: dict[str, np.ndarray], rank: int) -> np.ndarray:
    """Fraction of pooled-sentence variance kept by the first `rank` directions."""
    prompts = stacked_prompts(encoded)
    centered = prompts - prompts.mean(axis=0, keepdims=True)
    _, singular, _ = np.linalg.svd(centered, full_matrices=False)
    variance = singular.astype(np.float64) ** 2
    total = float(variance.sum())
    used = max(1, min(int(rank), variance.shape[0]))
    return (variance[:used] / max(total, 1e-12)).astype(np.float32)


def mean_centroids(encoded: dict[str, np.ndarray]) -> np.ndarray:
    rows = [l2_normalize(encoded[mood].mean(axis=0)) for mood in MOODS]
    return np.stack(rows, axis=0).astype(np.float32)


def mean_cosine_scores(images: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    return (l2_normalize(images) @ centroids.T).astype(np.float32)


def project_coordinates(images: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return project(images, basis)


def project_mood_scores(images: np.ndarray, encoded: dict[str, np.ndarray], rank: int) -> np.ndarray:
    """Cosine, inside the shared mood subspace, to each mood centroid."""
    basis = mood_subspace_basis(encoded, rank)
    image_coeff = project_coordinates(images, basis)
    mood_rows = []
    for mood in MOODS:
        centroid = encoded[mood].mean(axis=0, keepdims=True)
        mood_rows.append(l2_normalize(centroid @ basis)[0])
    moods = np.stack(mood_rows, axis=0)
    return (image_coeff @ moods.T).astype(np.float32)


def mix_mood_embeddings(images: np.ndarray, basis: np.ndarray, alpha: float) -> np.ndarray:
    """Concatenate the original vector with its mood-subspace projection."""
    return mix(images, project_coordinates(images, basis), alpha)


def mix_mood_scores(
    images: np.ndarray,
    encoded: dict[str, np.ndarray],
    rank: int,
    alpha: float,
) -> np.ndarray:
    basis = mood_subspace_basis(encoded, rank)
    mixed_images = mix_mood_embeddings(images, basis, alpha)
    mixed_moods = []
    for mood in MOODS:
        centroid = encoded[mood].mean(axis=0, keepdims=True)
        mixed_moods.append(mix(centroid, project_coordinates(centroid, basis), alpha)[0])
    moods = l2_normalize(np.stack(mixed_moods, axis=0))
    return (l2_normalize(mixed_images) @ moods.T).astype(np.float32)


def remove_mood_subspace(images: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return remove_subspace(images, basis)


def remove_mood_scores(images: np.ndarray, encoded: dict[str, np.ndarray], rank: int) -> np.ndarray:
    """Cosine of the residual image to the original mood centroids."""
    basis = mood_subspace_basis(encoded, rank)
    residual = remove_mood_subspace(images, basis)
    return mean_cosine_scores(residual, mean_centroids(encoded))


def control_scores(images: np.ndarray, encoded: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Baseline cosine plus project, mix, and remove arms."""
    images = np.asarray(images, dtype=np.float32)
    saved: dict[str, np.ndarray] = {"baseline": mean_cosine_scores(images, mean_centroids(encoded))}
    for rank in SVD_RANKS:
        saved[f"project_r{rank:02d}"] = project_mood_scores(images, encoded, rank)
    for alpha in MIX_ALPHAS:
        tag = int(round(alpha * 100))
        saved[f"mix_r{PRIMARY_RANK:02d}_a{tag:02d}"] = mix_mood_scores(images, encoded, PRIMARY_RANK, alpha)
    saved[f"remove_r{PRIMARY_RANK:02d}"] = remove_mood_scores(images, encoded, PRIMARY_RANK)
    return saved


def combine_projector_basis(left: np.ndarray, right: np.ndarray, rank: int, alpha: float = 0.5) -> np.ndarray:
    """Top left singular vectors of weighted bases [sqrt(alpha)*left, sqrt(1-alpha)*right].

    Mathematically identical to the top eigenvectors of alpha * P_left + (1 - alpha) * P_right
    for orthonormal column bases `left` and `right`, computed via thin SVD on rank <= 2*r.
    """
    weight = float(np.clip(alpha, 0.0, 1.0))
    if weight >= 1.0 - 1e-12:
        keep = max(1, min(int(rank), left.shape[1]))
        return np.asarray(left[:, :keep], dtype=np.float32)
    if weight <= 1e-12:
        keep = max(1, min(int(rank), right.shape[1]))
        return np.asarray(right[:, :keep], dtype=np.float32)
    stacked = np.concatenate(
        [
            np.sqrt(weight) * left.astype(np.float64),
            np.sqrt(1.0 - weight) * right.astype(np.float64),
        ],
        axis=1,
    )
    u, _, _ = np.linalg.svd(stacked, full_matrices=False)
    keep = max(1, min(int(rank), u.shape[1]))
    return u[:, :keep].astype(np.float32)


def principal_angles(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Angles, in radians, between two orthonormal column bases."""
    singular = np.linalg.svd(left.astype(np.float64).T @ right.astype(np.float64), compute_uv=False)
    return np.arccos(np.clip(singular, -1.0, 1.0)).astype(np.float32)


def centroid_capture(centroids: np.ndarray, basis: np.ndarray) -> float:
    """Share of centered-centroid energy that lies in `basis`."""
    centered = np.asarray(centroids, dtype=np.float64)
    centered = centered - centered.mean(axis=0, keepdims=True)
    total = float(np.sum(np.square(centered)))
    projected = centered @ basis.astype(np.float64) @ basis.astype(np.float64).T
    return float(np.sum(np.square(projected)) / max(total, 1e-12))


def cosine_in_basis(images: np.ndarray, centroids: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Cosine of basis-projected images to basis-projected centroids."""
    image_coeff = project_coordinates(images, basis)
    rows = [l2_normalize((np.asarray(centroid, dtype=np.float32) @ basis).reshape(-1)) for centroid in centroids]
    return (image_coeff @ np.stack(rows, axis=0).T).astype(np.float32)


def reference_split(counts: list[int], train_n: int = 20, seed: int = SEED) -> dict[str, dict[str, list[int]]]:
    """Per-mood train/holdout indexes. The holdout is every image not drawn for the basis."""
    rng = np.random.default_rng(seed)
    splits: dict[str, dict[str, list[int]]] = {}
    for mood, count in zip(MOODS, counts):
        usable = max(0, int(count))
        take = min(int(train_n), usable // 2)
        chosen = rng.choice(usable, size=take, replace=False) if take else np.array([], dtype=int)
        train = sorted(int(index) for index in chosen)
        holdout = [index for index in range(usable) if index not in set(train)]
        splits[mood] = {"train": train, "holdout": holdout}
    return splits


def leave_one_out(encoded: dict[str, np.ndarray]) -> dict[str, object]:
    """Assign each held-out sentence to the nearest leave-one-out mood mean."""
    correct = 0
    total = 0
    per_mood = {mood: {"n": 0, "correct": 0} for mood in MOODS}
    confusion = np.zeros((len(MOODS), len(MOODS)), dtype=np.int32)
    index = {mood: i for i, mood in enumerate(MOODS)}
    for mood in MOODS:
        matrix = encoded[mood]
        for held in range(matrix.shape[0]):
            centroids = []
            for other in MOODS:
                rows = encoded[other] if other != mood else np.delete(matrix, held, axis=0)
                centroids.append(l2_normalize(rows.mean(axis=0)))
            scores = l2_normalize(matrix[held]) @ np.stack(centroids).T
            pred_i = int(np.argmax(scores))
            hit = pred_i == index[mood]
            correct += int(hit)
            total += 1
            per_mood[mood]["n"] += 1
            per_mood[mood]["correct"] += int(hit)
            confusion[index[mood], pred_i] += 1
    return {
        "method": "centroid_cosine",
        "accuracy": float(correct / max(total, 1)),
        "correct": int(correct),
        "n": int(total),
        "per_mood": {
            mood: {
                "n": int(stats["n"]),
                "correct": int(stats["correct"]),
                "accuracy": float(stats["correct"] / max(int(stats["n"]), 1)),
            }
            for mood, stats in per_mood.items()
        },
        "confusion": confusion.tolist(),
        "moods": list(MOODS),
    }


def purity_centroids(
    reference: np.ndarray,
    counts: list[int],
    splits: dict[str, dict[str, list[int]]],
    *,
    mode: str = "raw",
    keep_ratio: float = 1.0,
    tau: float = 5.0,
) -> np.ndarray:
    """Per-mood reference centroids on train split with optional hard pruning or soft margin weighting."""
    blocks: list[np.ndarray] = []
    cursor = 0
    for mood, count in zip(MOODS, counts):
        mood_block = reference[cursor : cursor + int(count)]
        cursor += int(count)
        blocks.append(mood_block[splits[mood]["train"]].astype(np.float32))

    raw_means = np.stack([block.mean(axis=0) for block in blocks], axis=0).astype(np.float32)
    if mode == "raw":
        return raw_means
    raw_unit = l2_normalize(raw_means)
    refined = []
    for index, block in enumerate(blocks):
        sims = l2_normalize(block) @ raw_unit.T
        own = sims[:, index]
        other = np.max(np.delete(sims, index, axis=1), axis=1)
        margin = own - other
        if mode == "hard":
            keep_n = max(1, min(len(block), int(np.ceil(len(block) * float(keep_ratio)))))
            top_idx = np.argsort(margin)[::-1][:keep_n]
            refined.append(block[top_idx].mean(axis=0).astype(np.float32))
        elif mode == "soft":
            scaled = float(tau) * (margin - float(margin.max()))
            weights = np.exp(scaled).astype(np.float64)
            weights /= max(float(weights.sum()), 1e-12)
            weighted = (weights[:, None] * block.astype(np.float64)).sum(axis=0)
            refined.append(weighted.astype(np.float32))
        else:
            raise ValueError(f"Unknown purity mode: {mode}")
    return np.stack(refined, axis=0).astype(np.float32)


def filter_prompts_by_margin(
    encoded: dict[str, np.ndarray],
    *,
    keep_ratio: float = 1.0,
) -> dict[str, np.ndarray]:
    """Keep top-margin prompts per mood ranked by own-centroid minus nearest-other-centroid similarity."""
    ratio = float(keep_ratio)
    if ratio >= 1.0:
        return {mood: np.asarray(encoded[mood], dtype=np.float32) for mood in MOODS}
    centroids = mean_centroids(encoded)
    filtered: dict[str, np.ndarray] = {}
    for index, mood in enumerate(MOODS):
        block = l2_normalize(encoded[mood])
        sims = block @ centroids.T
        margin = sims[:, index] - np.max(np.delete(sims, index, axis=1), axis=1)
        keep_n = max(2, min(len(block), int(np.ceil(len(block) * ratio))))
        top_idx = sorted(int(i) for i in np.argsort(margin)[::-1][:keep_n])
        filtered[mood] = np.asarray(encoded[mood], dtype=np.float32)[top_idx]
    return filtered


def rank_prompts_by_margin(
    encoded: dict[str, np.ndarray],
    target_centroids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Order per-mood prompt embeddings by descending own-vs-nearest-other cosine margin."""
    centroids = l2_normalize(target_centroids) if target_centroids is not None else mean_centroids(encoded)
    ranked: dict[str, np.ndarray] = {}
    for index, mood in enumerate(MOODS):
        block = l2_normalize(encoded[mood])
        sims = block @ centroids.T
        margin = sims[:, index] - np.max(np.delete(sims, index, axis=1), axis=1)
        order = np.argsort(margin)[::-1]
        ranked[mood] = np.asarray(encoded[mood], dtype=np.float32)[order]
    return ranked


def audit_prompt_quality(
    prompt_pools: dict[str, dict[str, np.ndarray]],
    prompt_texts: dict[str, dict[str, list[str]]],
    ref_centroids: np.ndarray,
    *,
    basis: np.ndarray | None = None,
) -> dict[str, object]:
    """Track 4-A quality audit across prompt archetypes (negation blindness, length, Best/Worst sentences)."""
    import re

    neg_pattern = re.compile(r"\b(no|without|free|rather|never|zero)\b", flags=re.IGNORECASE)
    ref_unit = l2_normalize(ref_centroids)
    # Pool-level text centroids from union of available prompt pools per mood
    union_encoded = {
        mood: np.concatenate([pool[mood] for pool in prompt_pools.values()], axis=0)
        for mood in MOODS
    }
    txt_unit = mean_centroids(union_encoded)

    ref_proj = l2_normalize(ref_unit @ basis) if basis is not None else ref_unit
    txt_proj = l2_normalize(txt_unit @ basis) if basis is not None else txt_unit

    rows: list[dict[str, object]] = []
    for pool_name, encoded_map in prompt_pools.items():
        text_map = prompt_texts[pool_name]
        for mood_idx, mood in enumerate(MOODS):
            vecs = l2_normalize(encoded_map[mood])
            vecs_proj = l2_normalize(vecs @ basis) if basis is not None else vecs
            v_sims = vecs_proj @ ref_proj.T
            t_sims = vecs_proj @ txt_proj.T
            texts = text_map[mood]
            for j, sentence in enumerate(texts):
                v_margin = float(v_sims[j, mood_idx] - np.max(np.delete(v_sims[j], mood_idx)))
                t_margin = float(t_sims[j, mood_idx] - np.max(np.delete(t_sims[j], mood_idx)))
                has_neg = bool(neg_pattern.search(sentence))
                words = len(sentence.split())
                if pool_name == "original_120":
                    archetype = "Type A: 추상 선언형" if j < 4 else "Type B: 일반 착장형"
                elif pool_name == "contrastive_60":
                    archetype = "Type C: 부정어 대조형" if has_neg else "Type C*: 대조형(긍정)"
                elif pool_name == "positive_morpheme_60":
                    archetype = "Type D: 순수 긍정 형태소"
                else:
                    archetype = pool_name
                rows.append(
                    {
                        "pool": pool_name,
                        "archetype": archetype,
                        "mood": mood,
                        "sentence": sentence,
                        "words": int(words),
                        "has_negation": has_neg,
                        "visual_margin": v_margin,
                        "text_margin": t_margin,
                        "visual_own_cos": float(v_sims[j, mood_idx]),
                    }
                )

    def _summarize(subset: list[dict[str, object]]) -> dict[str, object]:
        if not subset:
            return {"count": 0, "visual_margin_mean": 0.0, "text_margin_mean": 0.0, "visual_win_rate": 0.0}
        v_margins = [float(r["visual_margin"]) for r in subset]
        t_margins = [float(r["text_margin"]) for r in subset]
        return {
            "count": len(subset),
            "visual_margin_mean": float(np.mean(v_margins)),
            "visual_margin_std": float(np.std(v_margins)),
            "text_margin_mean": float(np.mean(t_margins)),
            "visual_win_rate": float(np.mean([m > 0 for m in v_margins])),
        }

    # Aggregate by clean 4 archetypes (grouping C and C* by pool, plus explicit negation split)
    by_pool = {}
    pool_labels = {
        "Type A: 추상 선언형 (원본 20)": [r for r in rows if r["archetype"] == "Type A: 추상 선언형"],
        "Type B: 일반 착장형 (원본 100)": [r for r in rows if r["archetype"] == "Type B: 일반 착장형"],
        "Type C: 대조 프롬프트 (대조 60)": [r for r in rows if r["pool"] == "contrastive_60"],
        "Type D: 순수 긍정 형태소 (신규 60)": [r for r in rows if r["pool"] == "positive_morpheme_60"],
    }
    for key, subset in pool_labels.items():
        by_pool[key] = _summarize(subset)

    negation_split = {
        "has_negation": _summarize([r for r in rows if r["has_negation"]]),
        "no_negation": _summarize([r for r in rows if not r["has_negation"]]),
    }
    length_buckets = {
        "short_<=8w": _summarize([r for r in rows if int(r["words"]) <= 8]),
        "mid_9_12w": _summarize([r for r in rows if 9 <= int(r["words"]) <= 12]),
        "long_>=13w": _summarize([r for r in rows if int(r["words"]) >= 13]),
    }
    sorted_rows = sorted(rows, key=lambda r: float(r["visual_margin"]), reverse=True)
    return {
        "total_sentences": len(rows),
        "by_archetype": by_pool,
        "negation_split": negation_split,
        "length_buckets": length_buckets,
        "best_10": sorted_rows[:10],
        "worst_10": sorted_rows[-10:][::-1],
    }


def _eta2_1d(values: np.ndarray, labels: list[str]) -> float:
    if values.size < 2:
        return 0.0
    grand = float(values.mean())
    ss_total = float(np.sum(np.square(values - grand)))
    if ss_total <= 1e-12:
        return 0.0
    ss_between = 0.0
    for lbl in set(labels):
        mask = np.array([item == lbl for item in labels])
        grp = values[mask]
        if grp.size:
            ss_between += grp.size * float((grp.mean() - grand) ** 2)
    return float(ss_between / ss_total)


def decompose_factorial_sensitivity(
    encoded_pool: dict[str, np.ndarray],
    meta_rows: dict[str, list[dict[str, str]]],
    ref_centroids: np.ndarray,
) -> dict[str, object]:
    """ANOVA eta^2 sensitivity decomposition across silhouette, fabric, detail, mood_anchor, and template."""
    ref_unit = l2_normalize(ref_centroids)
    txt_unit = mean_centroids(encoded_pool)
    factors = ("silhouette", "fabric", "detail", "mood_anchor", "template")

    per_mood_eta: dict[str, dict[str, float]] = {}
    anchor_stats: dict[str, list[float]] = {"explicit": [], "none": []}
    template_stats: dict[str, list[float]] = {"noun_phrase": [], "outfit_wear": []}
    level_records: list[dict[str, object]] = []

    for mood_idx, mood in enumerate(MOODS):
        vecs = l2_normalize(encoded_pool[mood])
        v_sims = vecs @ ref_unit.T
        t_sims = vecs @ txt_unit.T
        v_margins = v_sims[:, mood_idx] - np.max(np.delete(v_sims, mood_idx, axis=1), axis=1)
        t_margins = t_sims[:, mood_idx] - np.max(np.delete(t_sims, mood_idx, axis=1), axis=1)
        rows = meta_rows[mood]

        per_mood_eta[mood] = {
            factor: _eta2_1d(v_margins, [row[factor] for row in rows])
            for factor in factors
        }
        for i, row in enumerate(rows):
            anchor_stats[row["mood_anchor"]].append(float(v_margins[i]))
            template_stats[row["template"]].append(float(v_margins[i]))

        mood_mean = float(v_margins.mean())
        for factor in ("silhouette", "fabric", "detail"):
            for level in sorted({row[factor] for row in rows}):
                idx = [i for i, r in enumerate(rows) if r[factor] == level]
                lvl_v = float(v_margins[idx].mean())
                lvl_t = float(t_margins[idx].mean())
                level_records.append(
                    {
                        "mood": mood,
                        "factor": factor,
                        "level": level,
                        "visual_margin": lvl_v,
                        "delta_vs_mood_mean": float(lvl_v - mood_mean),
                        "text_margin": lvl_t,
                    }
                )

    mean_eta = {
        factor: float(np.mean([per_mood_eta[m][factor] for m in MOODS]))
        for factor in factors
    }
    anchor_delta = float(np.mean(anchor_stats["explicit"]) - np.mean(anchor_stats["none"]))
    anchor_by_mood = {}
    for mood_idx, mood in enumerate(MOODS):
        vecs = l2_normalize(encoded_pool[mood])
        v_sims = vecs @ ref_unit.T
        v_margins = v_sims[:, mood_idx] - np.max(np.delete(v_sims, mood_idx, axis=1), axis=1)
        rows = meta_rows[mood]
        exp_m = [float(v_margins[i]) for i, r in enumerate(rows) if r["mood_anchor"] == "explicit"]
        non_m = [float(v_margins[i]) for i, r in enumerate(rows) if r["mood_anchor"] == "none"]
        anchor_by_mood[mood] = {
            "explicit_mean": float(np.mean(exp_m)),
            "none_mean": float(np.mean(non_m)),
            "delta": float(np.mean(exp_m) - np.mean(non_m)),
        }

    sorted_levels = sorted(level_records, key=lambda r: float(r["delta_vs_mood_mean"]), reverse=True)
    return {
        "total_prompts": int(sum(len(meta_rows[m]) for m in MOODS)),
        "mean_eta2": mean_eta,
        "per_mood_eta2": per_mood_eta,
        "anchor_summary": {
            "explicit_mean": float(np.mean(anchor_stats["explicit"])),
            "none_mean": float(np.mean(anchor_stats["none"])),
            "delta": anchor_delta,
            "by_mood": anchor_by_mood,
        },
        "template_summary": {
            "noun_phrase_mean": float(np.mean(template_stats["noun_phrase"])),
            "outfit_wear_mean": float(np.mean(template_stats["outfit_wear"])),
        },
        "top_levels": sorted_levels[:10],
        "bottom_levels": sorted_levels[-10:][::-1],
    }


def _opposing_mean_fast(scores: np.ndarray, pair_indices: list[tuple[int, int]]) -> float:
    total = 0.0
    for i, j in pair_indices:
        a = scores[:, i].astype(np.float64)
        b = scores[:, j].astype(np.float64)
        sa = float(a.std())
        sb = float(b.std())
        if sa < 1e-8 or sb < 1e-8:
            continue
        ca = a - float(a.mean())
        cb = b - float(b.mean())
        total += float(np.dot(ca, cb) / (len(a) * sa * sb))
    return float(total / max(len(pair_indices), 1))


def greedy_pareto_prompt_select(
    candidate_pool: dict[str, np.ndarray],
    candidate_texts: dict[str, list[str]],
    train_centroids: np.ndarray,
    ref_basis: np.ndarray,
    val_vecs: np.ndarray,
    val_counts: list[int],
    *,
    k_per_mood: int = 12,
    pool_cap: int = 36,
    alpha: float = 0.45,
    lam: float = 0.30,
) -> dict[str, object]:
    """Greedy forward selection on Val split maximizing (val_acc - lam * val_r_opp)."""
    train_unit = l2_normalize(train_centroids)
    mood_index = {m: i for i, m in enumerate(MOODS)}
    pair_indices = [(mood_index[a], mood_index[b]) for a, b in OPPOSING_PAIRS]

    val_true = np.concatenate(
        [np.full(int(cnt), idx, dtype=np.int64) for idx, cnt in enumerate(val_counts)]
    )
    val_total = max(len(val_true), 1)

    # Pre-rank each mood's candidates strictly using Train centroids (no Val leakage)
    top_indices: dict[str, list[int]] = {}
    selected_idx: dict[str, list[int]] = {}
    for m_idx, mood in enumerate(MOODS):
        vecs = l2_normalize(candidate_pool[mood])
        sims = vecs @ train_unit.T
        margin = sims[:, m_idx] - np.max(np.delete(sims, m_idx, axis=1), axis=1)
        order = [int(i) for i in np.argsort(margin)[::-1][: min(pool_cap, len(vecs))]]
        top_indices[mood] = order
        selected_idx[mood] = [order[0]]

    def _eval_val(sel_map: dict[str, np.ndarray]) -> tuple[float, float, float]:
        tb = mood_subspace_basis(sel_map, PRIMARY_RANK)
        cb = combine_projector_basis(tb, ref_basis, PRIMARY_RANK, alpha=float(alpha))
        scores = cosine_in_basis(val_vecs, train_centroids, cb)
        acc = float((scores.argmax(axis=1) == val_true).sum() / val_total)
        r_opp = _opposing_mean_fast(scores, pair_indices)
        return acc, r_opp, float(acc - float(lam) * r_opp)

    current_vecs = {
        mood: candidate_pool[mood][selected_idx[mood]] for mood in MOODS
    }
    for _step in range(1, int(k_per_mood)):
        for mood in MOODS:
            used = set(selected_idx[mood])
            best_cand = None
            best_obj = -1e9
            for cand_i in top_indices[mood]:
                if cand_i in used:
                    continue
                trial_vecs = dict(current_vecs)
                trial_vecs[mood] = np.concatenate(
                    [current_vecs[mood], candidate_pool[mood][cand_i : cand_i + 1]],
                    axis=0,
                )
                _, _, obj = _eval_val(trial_vecs)
                if obj > best_obj:
                    best_obj = obj
                    best_cand = cand_i
            if best_cand is not None:
                selected_idx[mood].append(best_cand)
                current_vecs[mood] = candidate_pool[mood][selected_idx[mood]]

    val_acc, val_r_opp, val_obj = _eval_val(current_vecs)
    return {
        "selected_pool": {m: current_vecs[m].astype(np.float32) for m in MOODS},
        "selected_texts": {m: [candidate_texts[m][i] for i in selected_idx[m]] for m in MOODS},
        "selected_indices": selected_idx,
        "val_acc": float(val_acc),
        "val_r_opp": float(val_r_opp),
        "val_obj": float(val_obj),
        "alpha": float(alpha),
        "lam": float(lam),
        "k_per_mood": int(k_per_mood),
    }
