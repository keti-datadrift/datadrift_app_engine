"""Unit checks for the shared mood subspace. No encoder and no images."""

from __future__ import annotations

import numpy as np

from geometry import (
    audit_prompt_quality,
    centroid_capture,
    combine_projector_basis,
    control_scores,
    filter_prompts_by_margin,
    mood_subspace_basis,
    principal_angles,
    project_mood_scores,
    purity_centroids,
    rank_prompts_by_margin,
    reference_split,
    remove_mood_subspace,
    variance_account,
)
from build_dataset_anatomy_notebook import domain_gap_metrics, image_visual_stats, token_category_entropy
from lexical_impact import (
    build_lexical_vocabulary,
    correlation_with_fixed_effects,
    subsampled_corpus_entropy,
    visual_topk_dispersion,
)
from protocol import MIX_ALPHAS, MOODS, PRIMARY_RANK, PROMPTS, SVD_RANKS, prompt_counts


def test_prompt_pool_size() -> None:
    counts = prompt_counts()
    assert list(counts) == list(MOODS)
    for mood, count in counts.items():
        assert 20 <= count <= 30, (mood, count)
        assert len(set(PROMPTS[mood])) == count


def test_shared_basis_shape_and_rank() -> None:
    rng = np.random.default_rng(0)
    encoded = {mood: rng.normal(size=(12, 32)).astype(np.float32) + index for index, mood in enumerate(MOODS)}
    basis = mood_subspace_basis(encoded, rank=4)
    assert basis.shape == (32, 4)
    gram = basis.T @ basis
    assert np.allclose(gram, np.eye(4), atol=1e-4)


def test_control_score_shapes() -> None:
    rng = np.random.default_rng(1)
    encoded = {mood: rng.normal(size=(8, 16)).astype(np.float32) + index for index, mood in enumerate(MOODS)}
    images = rng.normal(size=(5, 16)).astype(np.float32)
    scores = project_mood_scores(images, encoded, rank=PRIMARY_RANK)
    assert scores.shape == (5, len(MOODS))
    saved = control_scores(images, encoded)
    assert set(saved) >= {f"project_r{rank:02d}" for rank in SVD_RANKS}
    assert "baseline" in saved
    assert f"remove_r{PRIMARY_RANK:02d}" in saved
    for alpha in MIX_ALPHAS:
        assert f"mix_r{PRIMARY_RANK:02d}_a{int(round(alpha * 100)):02d}" in saved
    basis = mood_subspace_basis(encoded, PRIMARY_RANK)
    residual = remove_mood_subspace(images, basis)
    leaked = np.linalg.norm(residual @ basis, axis=1)
    assert np.all(leaked < 1e-4)


def test_variance_account_covers_shifted_moods() -> None:
    rng = np.random.default_rng(2)
    encoded = {mood: rng.normal(size=(10, 24)).astype(np.float32) + (index * 3) for index, mood in enumerate(MOODS)}
    account = variance_account(encoded)
    assert account["between_over_total"] > 0.5
    assert account["between_captured"]["4"] > 0.9
    share = account["sentence_share"]["4"]
    assert len(share) == 4
    assert 0.0 < sum(share) <= 1.0


def test_combined_basis_and_split() -> None:
    rng = np.random.default_rng(3)
    raw = rng.normal(size=(32, 4)).astype(np.float64)
    basis, _ = np.linalg.qr(raw)
    basis = basis[:, :4].astype(np.float32)
    combined = combine_projector_basis(basis, basis, 4)
    assert combined.shape == (32, 4)
    assert np.allclose(basis @ basis.T, combined @ combined.T, atol=1e-4)
    angles = principal_angles(basis, combined)
    assert np.all(angles < 1e-3)
    shifted = np.stack([np.full(32, index, dtype=np.float32) for index in range(5)])
    assert centroid_capture(shifted, basis) <= 1.0
    splits = reference_split([40, 40, 40, 40, 40], train_n=20, seed=42)
    assert list(splits) == list(MOODS)
    for mood in MOODS:
        train = splits[mood]["train"]
        holdout = splits[mood]["holdout"]
        assert len(train) == 20
        assert len(holdout) == 20
        assert set(train).isdisjoint(holdout)


def test_weighted_projector_and_purity():
    rng = np.random.default_rng(7)
    dim = 32
    left, _ = np.linalg.qr(rng.normal(size=(dim, 4)))
    right, _ = np.linalg.qr(rng.normal(size=(dim, 4)))
    left = left.astype(np.float32)
    right = right.astype(np.float32)

    b_half = combine_projector_basis(left, right, 4)
    b_half_explicit = combine_projector_basis(left, right, 4, alpha=0.5)
    assert np.allclose(np.abs(b_half @ b_half.T), np.abs(b_half_explicit @ b_half_explicit.T), atol=1e-5)

    b_left = combine_projector_basis(left, right, 4, alpha=1.0)
    b_right = combine_projector_basis(left, right, 4, alpha=0.0)
    assert np.allclose(b_left @ b_left.T, left @ left.T, atol=1e-5)
    assert np.allclose(b_right @ b_right.T, right @ right.T, atol=1e-5)

    # Synthetic 5 moods x 20 items where first 3 train items of mood 0 are noisy (pointing toward mood 1).
    proto = np.eye(5, dim, dtype=np.float32)
    counts = [20] * 5
    splits = reference_split(counts, train_n=10, seed=42)
    rows = [np.repeat(proto[i : i + 1], count, axis=0) for i, count in enumerate(counts)]
    for bad_idx in splits["minimal"]["train"][:3]:
        rows[0][bad_idx] = proto[1]
    ref = np.concatenate(rows, axis=0)
    c_raw = purity_centroids(ref, counts, splits, mode="raw")
    c_hard = purity_centroids(ref, counts, splits, mode="hard", keep_ratio=0.7)
    c_soft = purity_centroids(ref, counts, splits, mode="soft", tau=5.0)
    assert float(c_hard[0] @ proto[0]) > float(c_raw[0] @ proto[0])
    assert float(c_soft[0] @ proto[0]) > float(c_raw[0] @ proto[0])

    # Prompt margin filtering reduces pool size per mood and drops cross-mood outlier.
    encoded = {mood: np.repeat(proto[i : i + 1], 6, axis=0) for i, mood in enumerate(MOODS)}
    encoded["minimal"][0] = proto[1]
    filtered = filter_prompts_by_margin(encoded, keep_ratio=0.5)
    assert filtered["minimal"].shape == (3, dim)
    assert float((filtered["minimal"].mean(axis=0)) @ proto[0]) > float((encoded["minimal"].mean(axis=0)) @ proto[0])

    # Verify SVD projector combination equals explicit eigh(alpha*P_left + (1-alpha)*P_right)
    for alpha in (0.25, 0.45, 0.72):
        proj_ref = alpha * (left.astype(np.float64) @ left.astype(np.float64).T) + (1.0 - alpha) * (
            right.astype(np.float64) @ right.astype(np.float64).T
        )
        vals, vecs = np.linalg.eigh(proj_ref)
        b_eigh = vecs[:, np.argsort(vals)[::-1][:4]].astype(np.float32)
        b_svd = combine_projector_basis(left, right, 4, alpha=alpha)
        assert np.allclose(b_svd @ b_svd.T, b_eigh @ b_eigh.T, atol=1e-5)

    # Verify rank_prompts_by_margin puts misaligned prompt last and audit_prompt_quality aggregates cleanly
    ranked = rank_prompts_by_margin(encoded)
    assert np.allclose(ranked["minimal"][-1], proto[1])
    assert np.allclose(ranked["minimal"][0], proto[0])
    audit = audit_prompt_quality(
        {"original_120": encoded},
        {"original_120": {m: [f"{m} sample {i}" for i in range(6)] for m in MOODS}},
        proto,
    )
    assert audit["total_sentences"] == 30
    assert len(audit["best_10"]) == 10 and len(audit["worst_10"]) == 10



def test_dataset_anatomy_helpers() -> None:
    rows = [
        {"text_joined": "urban street graphic hoodie", "category_norm": "tops"},
        {"text_joined": "street style cargo pants", "category_norm": "bottoms"},
        {"text_joined": "classic street blazer", "category_norm": "outerwear"},
        {"text_joined": "street dress casual", "category_norm": "dresses"},
        {"text_joined": "technical gorpcore waterproof shell", "category_norm": "outerwear"},
        {"text_joined": "techwear jacket", "category_norm": "outerwear"},
    ]
    ent = token_category_entropy(rows, {"street": r"\bstreet\b", "techwear": r"\b(techwear|gorpcore)\b"})
    assert ent["street"]["doc_freq"] == 4.0
    assert ent["street"]["entropy_bits"] == 2.0
    assert ent["techwear"]["doc_freq"] == 2.0
    assert ent["techwear"]["entropy_bits"] == 0.0

    white_img = np.full((64, 64, 3), 252, dtype=np.uint8)
    white_img[16:48, 16:48] = 60
    dark_img = np.full((80, 40, 3), 40, dtype=np.uint8)
    dark_img[20:60, 10:30] = 200
    st_w = image_visual_stats(white_img)
    st_d = image_visual_stats(dark_img)
    assert st_w["is_white_bg"] == 1.0 and abs(st_w["aspect_ratio"] - 1.0) < 1e-6
    assert st_d["is_white_bg"] == 0.0 and abs(st_d["aspect_ratio"] - 0.5) < 1e-6

    a = np.eye(4, 8, dtype=np.float32)
    b = np.eye(4, 8, dtype=np.float32)
    c = np.roll(a, 4, axis=1)
    gap = domain_gap_metrics({"ds_a": a, "ds_b": b, "ds_c": c})
    cos_m = np.asarray(gap["centroid_cosine_distance"])
    assert abs(cos_m[0, 1]) < 1e-6 and cos_m[0, 2] > 0.9



def test_lexical_impact_helpers() -> None:
    vocab = build_lexical_vocabulary()
    assert len(vocab) == 85
    assert sum(1 for r in vocab if r["tier"] == "style_tag") == 40
    assert sum(1 for r in vocab if r["tier"] == "physical_attr") == 45

    rng = np.random.default_rng(7)
    tight = np.tile(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), (6, 1)) + 0.01 * rng.normal(size=(6, 8))
    spread = np.eye(6, 8)
    pool = np.concatenate([tight, spread], axis=0)
    q_vecs = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], np.mean(spread, axis=0)])
    disp = visual_topk_dispersion(q_vecs, pool, k=6)
    assert disp["dispersion"][0] < 0.05
    assert disp["dispersion"][1] > 0.90

    cats = ("tops", "bottoms", "outerwear", "dresses")
    rows_small = [{"text_joined": "tok_small", "category_norm": cats[i % 4]} for i in range(24)]
    rows_large = [{"text_joined": "tok_large", "category_norm": cats[i % 4]} for i in range(240)]
    rows_rare = [{"text_joined": "tok_rare", "category_norm": cats[i % 4]} for i in range(4)]
    sub = subsampled_corpus_entropy(
        rows_small + rows_large + rows_rare,
        {"small": r"\btok_small\b", "large": r"\btok_large\b", "rare": r"\btok_rare\b"},
        m_sub=12,
        n_boot=400,
        seed=42,
    )
    assert sub["small"]["eligible"] == 1.0 and sub["large"]["eligible"] == 1.0
    assert abs(sub["small"]["subsampled_entropy_bits"] - sub["large"]["subsampled_entropy_bits"]) < 0.15
    assert sub["rare"]["eligible"] == 0.0 and np.isnan(sub["rare"]["subsampled_entropy_bits"])

    groups = ["g0"] * 10 + ["g1"] * 10 + ["g2"] * 10
    x_list, y_list = [], []
    for g_idx in range(3):
        xg = np.linspace(0.0, 1.0, 10) + g_idx * 3.0
        yg = -xg + g_idx * 8.0
        x_list.append(xg)
        y_list.append(yg)
    st = correlation_with_fixed_effects(np.concatenate(x_list), np.concatenate(y_list), groups, n_perm=500, n_boot=500, seed=42)
    assert st["r_raw"] > 0.5 and st["r_within"] < -0.99 and st["perm_p_r_within"] < 0.01


if __name__ == "__main__":
    test_prompt_pool_size()
    test_shared_basis_shape_and_rank()
    test_control_score_shapes()
    test_variance_account_covers_shifted_moods()
    test_combined_basis_and_split()
    test_weighted_projector_and_purity()
    test_dataset_anatomy_helpers()
    test_lexical_impact_helpers()
    print("ok")
