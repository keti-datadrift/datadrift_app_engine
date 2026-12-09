"""Rigorous lexical ambiguity and prompt-impact analysis without private corpus or label leakage."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, rankdata

from controls import subspace_basis
from geometry import (
    combine_projector_basis,
    cosine_in_basis,
    l2_normalize,
    mean_centroids,
    mood_subspace_basis,
)
from protocol import MOODS, OPPOSING_PAIRS, PRIMARY_RANK

# 40 style & sub-style keywords (8 per mood) spanning broad umbrellas to tight subculture tags
EXAMPLE_ATTRIBUTE_SLOTS: dict[str, dict[str, list[str]]] = {
    "minimal": {
        "silhouette": ["clean straight-line", "relaxed-drape", "boxy-cut"],
        "fabric": ["matte wool", "fine-gauge merino", "crisp cotton"],
        "detail": ["hidden placket", "tonal stitching", "clean ankle hem"],
    },
    "street": {
        "silhouette": ["oversized dropped-shoulder", "baggy wide-leg", "boxy cropped-layer"],
        "fabric": ["brushed fleece", "washed carpenter denim", "color-blocked nylon"],
        "detail": ["screen-printed graphic", "logo embroidery and cap", "stacked cuffs and high-tops"],
    },
    "techwear": {
        "silhouette": ["articulated ergonomic-cut", "modular layered", "tapered storm-ready"],
        "fabric": ["waterproof technical shell", "matte ripstop nylon", "seam-taped softshell"],
        "detail": ["magnetic buckles and webbing straps", "zippered cargo pockets", "storm hood flap"],
    },
    "grunge": {
        "silhouette": ["slouched oversized-layer", "loose-draped", "thrift-fit"],
        "fabric": ["faded plaid flannel", "distressed denim", "worn-out chunky knit"],
        "detail": ["ripped knee detail", "frayed raw hems", "layering graphic tee and leather boots"],
    },
    "classic": {
        "silhouette": ["structured shoulder", "tailored cinched-waist", "pressed-pleat"],
        "fabric": ["worsted wool", "herringbone tweed", "pinpoint oxford cotton"],
        "detail": ["notched lapels and brass buttons", "button-down collar and penny loafers", "double-breasted front and brogues"],
    },
}

STYLE_KEYWORDS: dict[str, list[str]] = {
    "minimal": [
        "minimal",
        "minimalist",
        "normcore",
        "monochrome",
        "clean-lined",
        "understated",
        "scandinavian",
        "unadorned",
    ],
    "street": [
        "street",
        "streetwear",
        "urban",
        "skatewear",
        "hip-hop",
        "hypebeast",
        "street-style",
        "sporty-casual",
    ],
    "techwear": [
        "techwear",
        "gorpcore",
        "technical",
        "utilitarian",
        "cyberpunk-utility",
        "outdoor-tactical",
        "weatherproof",
        "modular",
    ],
    "grunge": [
        "grunge",
        "vintage",
        "90s-grunge",
        "punk-rock",
        "thrift-worn",
        "alt-rock",
        "distressed-look",
        "slacker",
    ],
    "classic": [
        "classic",
        "preppy",
        "tailored",
        "ivy-league",
        "heritage",
        "old-money",
        "sartorial",
        "smart-casual",
    ],
}

NEUTRAL_QUERY_TEMPLATES: tuple[str, ...] = (
    "a fashion photo of {term}",
    "full-body outfit featuring {term}",
    "clothing item in {term}",
    "{term} apparel look",
)

CARRIER_FRAMES: tuple[str, ...] = (
    "full-body everyday fashion outfit",
    "contemporary casual apparel coordinate",
    "modern layered clothing ensemble",
    "studio and street lookbook outfit",
    "person wearing coordinated daily garments",
    "cleanly photographed fashion styling look",
    "seasonal apparel outfit with shoes",
    "complete head-to-toe clothing look",
)

# Distinctive anchor token pattern per slot for fair corpus lookup (no arbitrary broad words)
_PHYSICAL_CORPUS_PATTERNS: dict[str, str] = {
    "clean straight-line": r"\bstraight[\s-]?(line|leg)\b",
    "understated relaxed-drape": r"\brelaxed\b",
    "architectural boxy-cut": r"\bboxy\b",
    "matte worsted wool": r"\b(worsted|wool)\b",
    "smooth fine-gauge merino": r"\bmerino\b",
    "crisp high-density cotton": r"\bcotton\b",
    "hidden placket and collarless neckline": r"\bcollarless\b",
    "flat-front crease and tonal stitching": r"\bflat[\s-]?front\b",
    "clean ankle hem and plain leather flats": r"\bankle\b",
    "oversized dropped-shoulder": r"\boversized\b",
    "baggy wide-leg": r"\b(baggy|wide[\s-]?leg)\b",
    "boxy cropped-layer": r"\bcropped\b",
    "heavyweight brushed fleece": r"\bfleece\b",
    "washed rigid carpenter denim": r"\bdenim\b",
    "crisp color-blocked nylon": r"\bnylon\b",
    "bold screen-printed graphic and skate sneakers": r"\bgraphic\b",
    "logo embroidery, cap, and crossbody sling": r"\bembroid(?:ery|ered)\b",
    "stacked cuffs and retro high-top trainers": r"\bhigh[\s-]?top\b",
    "articulated ergonomic-cut": r"\bergonomic\b",
    "modular utility-layered": r"\butility\b",
    "tapered storm-ready": r"\btapered\b",
    "waterproof 3-layer Gore-Tex shell": r"\bwaterproof\b",
    "matte ripstop DWR nylon": r"\bripstop\b",
    "seam-taped technical softshell": r"\bsoftshell\b",
    "Fidlock magnetic buckles and webbing straps": r"\bstrap(?:s)?\b",
    "zippered gusset cargo pockets and bungee cords": r"\bcargo\b",
    "storm hood flap and lugged trail runners": r"\bhood\b",
    "slouched oversized-layer": r"\bslouch(?:ed|y)\b",
    "careless loose-draped": r"\bloose\b",
    "stretched thrift-fit": r"\bthrift\b",
    "sun-faded plaid cotton flannel": r"\bflannel\b",
    "acid-washed distressed denim": r"\bdistressed\b",
    "pilling worn-out chunky knit": r"\bknit\b",
    "shredded knee holes and scuffed combat boots": r"\bcombat\s+boot(?:s)?\b",
    "frayed raw hems and bleach-splattered wash": r"\bfrayed\b",
    "layering band tee and worn leather boots": r"\bleather\s+boot(?:s)?\b",
    "structured padded-shoulder": r"\bpadded\b",
    "tailored cinched-waist": r"\btailored\b",
    "sharp pressed-pleat": r"\bpleat(?:ed|s)?\b",
    "navy worsted blazer wool": r"\bblazer\b",
    "herringbone heritage tweed": r"\btweed\b",
    "crisp pinpoint oxford cotton": r"\boxford\b",
    "notched lapels, brass buttons, and silk repp tie": r"\blapel(?:s)?\b",
    "button-down collar, leather dress belt, and penny loafers": r"\bloafer(?:s)?\b",
    "double-breasted front, pocket square, and polished brogues": r"\bdouble[\s-]?breasted\b",
}


def corpus_pattern_for_term(term: str, tier: str) -> str:
    """Return a clean regex pattern for matching `term` in public e-commerce metadata."""
    if tier == "style_tag":
        escaped = re.escape(term.strip().lower()).replace(r"\-", r"[\s-]?")
        return rf"\b{escaped}\b"
    if term in _PHYSICAL_CORPUS_PATTERNS:
        return _PHYSICAL_CORPUS_PATTERNS[term]
    escaped = re.escape(term.strip().lower()).replace(r"\-", r"[\s-]?")
    return rf"\b{escaped}\b"


def build_lexical_vocabulary() -> list[dict[str, str]]:
    """Build the N=85 2-tier vocabulary: 40 style keywords + 45 physical attribute slots."""
    vocab: list[dict[str, str]] = []
    idx = 0
    for mood in MOODS:
        for kw in STYLE_KEYWORDS[mood]:
            vocab.append(
                {
                    "term_id": f"T{idx:02d}_{mood}_style",
                    "term": kw,
                    "mood": mood,
                    "tier": "style_tag",
                    "subkind": "style_tag",
                    "corpus_regex": corpus_pattern_for_term(kw, "style_tag"),
                }
            )
            idx += 1
        spec = EXAMPLE_ATTRIBUTE_SLOTS[mood]
        for subkind in ("silhouette", "fabric", "detail"):
            for phrase in spec[subkind]:
                vocab.append(
                    {
                        "term_id": f"T{idx:02d}_{mood}_{subkind}",
                        "term": phrase,
                        "mood": mood,
                        "tier": "physical_attr",
                        "subkind": subkind,
                        "corpus_regex": corpus_pattern_for_term(phrase, "physical_attr"),
                    }
                )
                idx += 1
    return vocab


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def visual_topk_dispersion(
    query_vecs: np.ndarray,
    unlabeled_pool: np.ndarray,
    k: int = 30,
) -> dict[str, np.ndarray]:
    """Measure Top-K visual dispersion (1 - mean pairwise off-diagonal cosine) on unlabeled images."""
    q_unit = _unit_rows(query_vecs)
    p_unit = _unit_rows(unlabeled_pool)
    n_q = q_unit.shape[0]
    n_p = p_unit.shape[0]
    k_eff = min(max(int(k), 1), n_p)

    sims = q_unit @ p_unit.T  # (N_q, N_p)
    topk_indices = np.argsort(-sims, axis=1)[:, :k_eff]
    topk_sims = np.take_along_axis(sims, topk_indices, axis=1)

    dispersion = np.zeros(n_q, dtype=np.float64)
    sharpness = np.zeros(n_q, dtype=np.float64)
    mean_sim_all = sims.mean(axis=1)
    for i in range(n_q):
        top_vecs = p_unit[topk_indices[i]]  # (k_eff, D)
        if k_eff <= 1:
            dispersion[i] = 0.0
        else:
            gram = top_vecs @ top_vecs.T
            off_sum = float(gram.sum() - np.trace(gram))
            mean_pair_cos = off_sum / float(k_eff * (k_eff - 1))
            dispersion[i] = 1.0 - mean_pair_cos
        sharpness[i] = float(topk_sims[i].mean() - mean_sim_all[i])

    return {
        "dispersion": dispersion,
        "sharpness": sharpness,
        "topk_indices": topk_indices,
        "topk_sims": topk_sims,
    }


def _shannon_entropy_bits(labels: list[str]) -> float:
    n = len(labels)
    if n == 0:
        return 0.0
    counts: dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    ent = 0.0
    for cnt in counts.values():
        p = cnt / n
        if p > 0.0:
            ent -= p * math.log2(p)
    return float(ent)


def subsampled_corpus_entropy(
    rows: list[dict[str, Any]],
    token_patterns: dict[str, str],
    *,
    m_sub: int = 12,
    n_boot: int = 200,
    seed: int = 42,
    text_key: str = "text_joined",
    cat_key: str = "category_norm",
) -> dict[str, dict[str, float]]:
    """Compute sample-size-equalized bootstrap conditional category entropy H_sub(Cat | Token)."""
    rng = np.random.default_rng(int(seed))
    total_docs = max(len(rows), 1)
    out: dict[str, dict[str, float]] = {}

    for name, pat in token_patterns.items():
        rx = re.compile(pat, flags=re.IGNORECASE)
        matched_cats: list[str] = []
        for row in rows:
            txt = str(row.get(text_key) or "")
            if rx.search(txt):
                cat = str(row.get(cat_key) or "unknown").strip().lower() or "unknown"
                matched_cats.append(cat)

        df = len(matched_cats)
        raw_ent = _shannon_entropy_bits(matched_cats)
        uniq = len(set(matched_cats))
        eligible = float(df >= m_sub)
        if df >= m_sub:
            cat_arr = np.array(matched_cats, dtype=object)
            boot_ents = np.empty(int(n_boot), dtype=np.float64)
            for b in range(int(n_boot)):
                sample_idx = rng.choice(df, size=int(m_sub), replace=False)
                boot_ents[b] = _shannon_entropy_bits(cat_arr[sample_idx].tolist())
            sub_ent = float(boot_ents.mean())
            sub_std = float(boot_ents.std())
        else:
            sub_ent = float("nan")
            sub_std = float("nan")

        out[name] = {
            "doc_freq": float(df),
            "doc_share": float(df / total_docs),
            "unique_cats": float(uniq),
            "raw_entropy_bits": raw_ent,
            "ceil_bits": float(math.log2(df)) if df > 1 else 0.0,
            "subsampled_entropy_bits": sub_ent,
            "subsampled_entropy_std": sub_std,
            "eligible": eligible,
        }
    return out


def _pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a.astype(np.float64) - float(np.mean(a))
    bc = b.astype(np.float64) - float(np.mean(b))
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(ac, bc) / denom)


def _pearson_batch(a: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
    ac = a.astype(np.float64) - float(np.mean(a))
    ac_norm = float(np.linalg.norm(ac))
    if ac_norm < 1e-12:
        return np.zeros(b_mat.shape[0], dtype=np.float64)
    au = ac / ac_norm
    bc = b_mat.astype(np.float64) - b_mat.mean(axis=1, keepdims=True)
    b_norms = np.linalg.norm(bc, axis=1)
    dots = bc @ au
    res = np.zeros(b_mat.shape[0], dtype=np.float64)
    mask = b_norms >= 1e-12
    res[mask] = dots[mask] / b_norms[mask]
    return res


def correlation_with_fixed_effects(
    x: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    *,
    n_perm: int = 10000,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute raw and within-group demeaned Pearson/Spearman correlations, permutation p, and bootstrap CI."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = len(xv)
    assert len(yv) == n and len(groups) == n

    rng = np.random.default_rng(int(seed))
    unique_groups = sorted(set(groups))
    group_slices = [np.array([i for i, g in enumerate(groups) if g == ug], dtype=np.int64) for ug in unique_groups]

    # Raw Pearson & Spearman
    r_raw = _pearson_1d(xv, yv)
    rx_raw = rankdata(xv)
    ry_raw = rankdata(yv)
    rho_raw = _pearson_1d(rx_raw, ry_raw)

    # Within-group demeaning
    x_dm = np.empty_like(xv)
    y_dm = np.empty_like(yv)
    for idxs in group_slices:
        x_dm[idxs] = xv[idxs] - xv[idxs].mean()
        y_dm[idxs] = yv[idxs] - yv[idxs].mean()
    r_within = _pearson_1d(x_dm, y_dm)
    rx_dm = rankdata(x_dm)
    ry_dm = rankdata(y_dm)
    rho_within = _pearson_1d(rx_dm, ry_dm)

    # Permutation tests (n_perm)
    perm_global_y = np.empty((int(n_perm), n), dtype=np.float64)
    perm_global_ry = np.empty((int(n_perm), n), dtype=np.float64)
    perm_within_y = np.empty((int(n_perm), n), dtype=np.float64)
    perm_within_ry = np.empty((int(n_perm), n), dtype=np.float64)

    for b in range(int(n_perm)):
        p_all = rng.permutation(n)
        perm_global_y[b] = yv[p_all]
        perm_global_ry[b] = ry_raw[p_all]
        for idxs in group_slices:
            p_g = idxs[rng.permutation(len(idxs))]
            perm_within_y[b, idxs] = y_dm[p_g]
            perm_within_ry[b, idxs] = ry_dm[p_g]

    r_perm_raw = _pearson_batch(xv, perm_global_y)
    rho_perm_raw = _pearson_batch(rx_raw, perm_global_ry)
    r_perm_within = _pearson_batch(x_dm, perm_within_y)
    rho_perm_within = _pearson_batch(rx_dm, perm_within_ry)

    p_r_raw = float((1 + np.sum(np.abs(r_perm_raw) >= abs(r_raw) - 1e-12)) / (int(n_perm) + 1))
    p_rho_raw = float((1 + np.sum(np.abs(rho_perm_raw) >= abs(rho_raw) - 1e-12)) / (int(n_perm) + 1))
    p_r_within = float((1 + np.sum(np.abs(r_perm_within) >= abs(r_within) - 1e-12)) / (int(n_perm) + 1))
    p_rho_within = float((1 + np.sum(np.abs(rho_perm_within) >= abs(rho_within) - 1e-12)) / (int(n_perm) + 1))

    # Bootstrap 95% CIs (raw + stratified within-group)
    boot_raw_x = np.empty((int(n_boot), n), dtype=np.float64)
    boot_raw_y = np.empty((int(n_boot), n), dtype=np.float64)
    boot_dm_x = np.empty((int(n_boot), n), dtype=np.float64)
    boot_dm_y = np.empty((int(n_boot), n), dtype=np.float64)

    idx_raw = rng.integers(0, n, size=(int(n_boot), n))
    boot_raw_x = xv[idx_raw]
    boot_raw_y = yv[idx_raw]

    for idxs in group_slices:
        ng = len(idxs)
        draw = idxs[rng.integers(0, ng, size=(int(n_boot), ng))]
        xg = xv[draw]
        yg = yv[draw]
        boot_dm_x[:, idxs] = xg - xg.mean(axis=1, keepdims=True)
        boot_dm_y[:, idxs] = yg - yg.mean(axis=1, keepdims=True)

    # Batch paired Pearson
    def _batch_pair_r(a_mat: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
        ac = a_mat - a_mat.mean(axis=1, keepdims=True)
        bc = b_mat - b_mat.mean(axis=1, keepdims=True)
        denom = np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1)
        out_r = np.zeros(a_mat.shape[0], dtype=np.float64)
        mask = denom >= 1e-12
        out_r[mask] = np.sum(ac[mask] * bc[mask], axis=1) / denom[mask]
        return out_r

    boot_r_raw = _batch_pair_r(boot_raw_x, boot_raw_y)
    boot_r_within = _batch_pair_r(boot_dm_x, boot_dm_y)
    raw_lo, raw_hi = np.percentile(boot_r_raw, [2.5, 97.5])
    w_lo, w_hi = np.percentile(boot_r_within, [2.5, 97.5])

    return {
        "n": float(n),
        "r_raw": float(r_raw),
        "rho_raw": float(rho_raw),
        "perm_p_r_raw": float(p_r_raw),
        "perm_p_rho_raw": float(p_rho_raw),
        "ci95_raw_lo": float(raw_lo),
        "ci95_raw_hi": float(raw_hi),
        "r_within": float(r_within),
        "rho_within": float(rho_within),
        "perm_p_r_within": float(p_r_within),
        "perm_p_rho_within": float(p_rho_within),
        "ci95_within_lo": float(w_lo),
        "ci95_within_hi": float(w_hi),
    }


def _mood_margins(vecs: np.ndarray, centroids_unit: np.ndarray, mood_idx: int) -> np.ndarray:
    v_unit = l2_normalize(vecs)
    sims = v_unit @ centroids_unit.T
    target = sims[:, mood_idx]
    other = np.max(np.delete(sims, mood_idx, axis=1), axis=1)
    return (target - other).astype(np.float64)


def _opposing_mean_fast(scores: np.ndarray, pair_indices: list[tuple[int, int]]) -> float:
    total = 0.0
    for i, j in pair_indices:
        a = scores[:, i].astype(np.float64)
        b = scores[:, j].astype(np.float64)
        sa = float(a.std())
        sb = float(b.std())
        if sa < 1e-8 or sb < 1e-8:
            continue
        total += float(np.dot(a - float(a.mean()), b - float(b.mean())) / (len(a) * sa * sb))
    return float(total / max(len(pair_indices), 1))


def evaluate_contextual_insertion_margins(
    vocab: list[dict[str, str]],
    base_carrier_vecs: np.ndarray,        # (n_frames, D)
    inserted_carrier_vecs: np.ndarray,    # (N_terms, n_frames, D)
    query_vecs: np.ndarray,               # (N_terms, D)
    splits_30: list[dict[str, Any]],
    baseline_slot_none: dict[str, np.ndarray],
    *,
    alpha: float = 0.45,
) -> list[dict[str, Any]]:
    """Measure paired contextual insertion delta margin (Train & Blind Test) and 4D basis delta accuracy."""
    mood_index = {m: i for i, m in enumerate(MOODS)}
    pair_indices = [(mood_index[a], mood_index[b]) for a, b in OPPOSING_PAIRS]

    # Precompute 30-seed train/test unit centroids and baseline 4D test accuracies
    seed_cache: list[dict[str, Any]] = []
    base_pool = {
        m: np.concatenate([baseline_slot_none[m], base_carrier_vecs], axis=0).astype(np.float32)
        for m in MOODS
    }
    base_tb = mood_subspace_basis(base_pool, PRIMARY_RANK)

    for sc in splits_30:
        train_c = l2_normalize(sc["train_centroids"])
        test_vecs = sc["test_vecs"]
        test_counts = sc["test_counts"]
        cursor = 0
        test_c_rows = []
        test_true = []
        for m_i, cnt in enumerate(test_counts):
            blk = test_vecs[cursor : cursor + cnt]
            test_c_rows.append(blk.mean(axis=0))
            test_true.append(np.full(cnt, m_i, dtype=np.int64))
            cursor += cnt
        test_c = l2_normalize(np.stack(test_c_rows, axis=0))
        y_true = np.concatenate(test_true)

        base_cb = combine_projector_basis(base_tb, sc["ref_basis"], PRIMARY_RANK, alpha=float(alpha))
        base_scores = cosine_in_basis(test_vecs, sc["train_centroids"], base_cb)
        base_acc = float(np.mean(base_scores.argmax(axis=1) == y_true))
        base_ropp = _opposing_mean_fast(base_scores, pair_indices)

        # Base carrier margins per mood for each seed
        base_margin_tr = {m: float(_mood_margins(base_carrier_vecs, train_c, mood_index[m]).mean()) for m in MOODS}
        base_margin_te = {m: float(_mood_margins(base_carrier_vecs, test_c, mood_index[m]).mean()) for m in MOODS}
        seed_cache.append(
            {
                "train_unit": train_c,
                "test_unit": test_c,
                "train_centroids": sc["train_centroids"],
                "ref_basis": sc["ref_basis"],
                "test_vecs": test_vecs,
                "y_true": y_true,
                "base_acc": base_acc,
                "base_ropp": base_ropp,
                "base_margin_tr": base_margin_tr,
                "base_margin_te": base_margin_te,
            }
        )

    out_records: list[dict[str, Any]] = []
    for i, entry in enumerate(vocab):
        mood = entry["mood"]
        m_idx = mood_index[mood]
        ins_vecs = inserted_carrier_vecs[i]
        q_vec = query_vecs[i : i + 1]

        # Build perturbed pool once (text basis does not depend on visual split!)
        pert_pool = dict(base_pool)
        pert_pool[mood] = np.concatenate([base_pool[mood], ins_vecs], axis=0).astype(np.float32)
        pert_tb = mood_subspace_basis(pert_pool, PRIMARY_RANK)

        dm_tr_list = []
        dm_te_list = []
        standalone_te_list = []
        d_acc_list = []
        d_ropp_list = []

        for sc in seed_cache:
            m_ins_tr = float(_mood_margins(ins_vecs, sc["train_unit"], m_idx).mean())
            m_ins_te = float(_mood_margins(ins_vecs, sc["test_unit"], m_idx).mean())
            dm_tr_list.append(m_ins_tr - sc["base_margin_tr"][mood])
            dm_te_list.append(m_ins_te - sc["base_margin_te"][mood])
            standalone_te_list.append(float(_mood_margins(q_vec, sc["test_unit"], m_idx)[0]))

            cb = combine_projector_basis(pert_tb, sc["ref_basis"], PRIMARY_RANK, alpha=float(alpha))
            scores = cosine_in_basis(sc["test_vecs"], sc["train_centroids"], cb)
            acc = float(np.mean(scores.argmax(axis=1) == sc["y_true"]))
            ropp = _opposing_mean_fast(scores, pair_indices)
            d_acc_list.append(acc - sc["base_acc"])
            d_ropp_list.append(ropp - sc["base_ropp"])

        out_records.append(
            {
                **entry,
                "delta_margin_train": float(np.mean(dm_tr_list)),
                "delta_margin_test": float(np.mean(dm_te_list)),
                "delta_margin_test_std": float(np.std(dm_te_list)),
                "standalone_margin_test": float(np.mean(standalone_te_list)),
                "delta_acc_test": float(np.mean(d_acc_list)),
                "delta_r_opp_test": float(np.mean(d_ropp_list)),
            }
        )

    return out_records


def two_sample_style_vs_physical(records: list[dict[str, Any]], x_key: str = "disp_k30") -> dict[str, float]:
    """Compare visual dispersion distributions between style_tag (N=40) and physical_attr (N=45)."""
    s_vals = np.array([float(r[x_key]) for r in records if r["tier"] == "style_tag"], dtype=np.float64)
    p_vals = np.array([float(r[x_key]) for r in records if r["tier"] == "physical_attr"], dtype=np.float64)
    stat = mannwhitneyu(s_vals, p_vals, alternative="two-sided")
    return {
        "style_mean": float(s_vals.mean()),
        "style_std": float(s_vals.std()),
        "style_median": float(np.median(s_vals)),
        "physical_mean": float(p_vals.mean()),
        "physical_std": float(p_vals.std()),
        "physical_median": float(np.median(p_vals)),
        "mannwhitney_u": float(stat.statistic),
        "mannwhitney_p": float(stat.pvalue),
    }


def eval_prompt_pool_30seed(
    label: str,
    pool: dict[str, np.ndarray],
    splits_30: list[dict[str, Any]],
    unmasked_retail: np.ndarray,
    *,
    alpha: float,
) -> dict[str, Any]:
    """Evaluate a 5-mood text prompt pool across all 30 blind Test splits + unmasked Retail sanity."""
    mood_index = {m: i for i, m in enumerate(MOODS)}
    pair_indices = [(mood_index[a], mood_index[b]) for a, b in OPPOSING_PAIRS]
    tb = mood_subspace_basis(pool, PRIMARY_RANK)

    test_accs, txt_accs, test_ropps = [], [], []
    per_mood_all = {m: [] for m in MOODS}
    conf_sum = np.zeros((len(MOODS), len(MOODS)), dtype=np.float64)

    for sc in splits_30:
        cb = combine_projector_basis(tb, sc["ref_basis"], PRIMARY_RANK, alpha=float(alpha))
        y_true = np.concatenate([np.full(cnt, i, dtype=np.int64) for i, cnt in enumerate(sc["test_counts"])])
        comb_scores = cosine_in_basis(sc["test_vecs"], sc["train_centroids"], cb)
        txt_scores = cosine_in_basis(sc["test_vecs"], sc["train_centroids"], tb)
        preds = comb_scores.argmax(axis=1)
        test_accs.append(float(np.mean(preds == y_true)))
        txt_accs.append(float(np.mean(txt_scores.argmax(axis=1) == y_true)))
        test_ropps.append(_opposing_mean_fast(comb_scores, pair_indices))
        for i, m in enumerate(MOODS):
            mask = y_true == i
            per_mood_all[m].append(float(np.mean(preds[mask] == i)))
            for j in range(len(MOODS)):
                conf_sum[i, j] += float(np.sum(preds[mask] == j))

    sc0 = splits_30[0]
    cb0 = combine_projector_basis(tb, sc0["ref_basis"], PRIMARY_RANK, alpha=float(alpha))
    txt_c = mean_centroids(pool)
    r_scores = cosine_in_basis(unmasked_retail, sc0["train_centroids"], cb0)
    t_scores = cosine_in_basis(unmasked_retail, txt_c, cb0)
    agr_hits = int(np.sum(r_scores.argmax(axis=1) == t_scores.argmax(axis=1)))
    ret_ropp = _opposing_mean_fast(r_scores, pair_indices)
    conf_pct = (conf_sum / np.maximum(conf_sum.sum(axis=1, keepdims=True), 1.0)) * 100.0

    return {
        "label": label,
        "n_prompts": int(pool[MOODS[0]].shape[0]),
        "alpha": float(alpha),
        "txt_only_mean": float(np.mean(txt_accs)),
        "test_acc_mean": float(np.mean(test_accs)),
        "test_acc_std": float(np.std(test_accs)),
        "test_r_opp_mean": float(np.mean(test_ropps)),
        "retail_r_opp": float(ret_ropp),
        "retail_agr_rate": float(agr_hits / max(len(unmasked_retail), 1)),
        "per_mood_test": {m: float(np.mean(per_mood_all[m])) for m in MOODS},
        "conf_pct": conf_pct.tolist(),
    }
