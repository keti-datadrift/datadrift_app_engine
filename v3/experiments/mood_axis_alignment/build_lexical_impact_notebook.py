"""Run generic N=85 lexical dispersion & fixed-effect statistical evaluation and build its Jupyter Notebook."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RANKING = HERE.parent / "attribute_conditioned_ranking"
ATTR_DIR = HERE.parent / "attribute_embedding"

for p in (HERE,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
for p in (RANKING, ATTR_DIR):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from build_dataset_anatomy_notebook import PUBLIC_DATASETS  # noqa: E402
from controls import subspace_basis  # noqa: E402
from geometry import combine_projector_basis, cosine_in_basis, l2_normalize, mood_subspace_basis  # noqa: E402
from google_ref import collect_references, load_or_embed  # noqa: E402
from lexical_impact import (  # noqa: E402
    CARRIER_FRAMES,
    EXAMPLE_ATTRIBUTE_SLOTS,
    NEUTRAL_QUERY_TEMPLATES,
    build_lexical_vocabulary,
    correlation_with_fixed_effects,
    eval_prompt_pool_30seed,
    evaluate_contextual_insertion_margins,
    subsampled_corpus_entropy,
    two_sample_style_vs_physical,
    visual_topk_dispersion,
)
from protocol import MODEL_ID, MOODS, OPT_SEEDS_30, PRIMARY_RANK, PROJECT_ID, PROMPTS  # noqa: E402
from run_mask_experiment import _load_inputs  # noqa: E402
from text_encode import encode_prompt_groups  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "mood_axis_alignment" / "lexical_impact"


def _resolve_path(path_str: str) -> str:
    p = Path(path_str)
    return str(p if p.is_absolute() else (ROOT / p))


def _build_3way_splits(blocks: list[np.ndarray], train_ratio: float = 0.6, val_ratio: float = 0.2) -> list[dict]:
    splits: list[dict] = []
    for seed in OPT_SEEDS_30:
        rng = np.random.default_rng(int(seed) + 777)
        train_c_list, val_blocks, test_blocks = [], [], []
        val_counts, test_counts = [], []
        for block in blocks:
            n = len(block)
            n_tr = max(1, int(round(n * train_ratio)))
            n_va = max(1, int(round(n * val_ratio)))
            perm = rng.permutation(n)
            tr = perm[:n_tr]
            va = np.sort(perm[n_tr : n_tr + n_va])
            te = np.sort(perm[n_tr + n_va :])
            train_c_list.append(block[tr].mean(axis=0))
            val_blocks.append(block[va])
            test_blocks.append(block[te])
            val_counts.append(len(va))
            test_counts.append(len(te))
        train_c = np.stack(train_c_list, axis=0).astype(np.float32)
        ref_b = subspace_basis(train_c, PRIMARY_RANK)
        splits.append(
            {
                "seed": int(seed),
                "train_centroids": train_c,
                "ref_basis": ref_b,
                "val_vecs": np.concatenate(val_blocks, axis=0).astype(np.float32),
                "val_counts": val_counts,
                "test_vecs": np.concatenate(test_blocks, axis=0).astype(np.float32),
                "test_counts": test_counts,
            }
        )
    return splits


def run_experiment_and_cache(out_dir: Path = OUT_DIR, *, force_recompute: bool = False) -> Path:
    """Compute unlabeled Top-K visual dispersion, fixed-effect correlations, and A/B pool comparison."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "summary.json"
    bases_path = out_dir / "bases.npz"
    unlabeled_meta_path = cache_dir / "unlabeled_records.json"
    topk_path = cache_dir / "topk_indices.npz"
    lex_emb_path = cache_dir / "lexical_embeddings.npz"

    if (
        not force_recompute
        and summary_path.exists()
        and bases_path.exists()
        and unlabeled_meta_path.exists()
        and topk_path.exists()
    ):
        return summary_path

    # 1. Build unlabeled pool from local catalog + public datasets
    retail_rows, _, _, _, extra = _load_inputs()
    unmasked_retail = extra["original_retail"].astype(np.float32)
    sample_items = json.loads((ROOT / "artifacts" / "mood_axis_alignment" / PROJECT_ID / "sample.json").read_text(encoding="utf-8"))["items"]

    pub_npz = np.load(ROOT / "artifacts" / "mood_axis_alignment" / "dataset_anatomy" / "cache" / "public_embeddings.npz")
    anat_meta = json.loads((ROOT / "artifacts" / "mood_axis_alignment" / "dataset_anatomy" / "cache" / "meta_samples.json").read_text(encoding="utf-8"))

    unlabeled_records: list[dict[str, Any]] = []
    for row in retail_rows:
        item = sample_items[int(row["sample_index"])]
        unlabeled_records.append(
            {
                "domain": "catalog",
                "label": f"Catalog · {item.get('family', '')}",
                "image_path": _resolve_path(item["image_path"]),
                "meta_text": f"ID: {item.get('product_id', '')}",
            }
        )

    pub_blocks = []
    for ds_key, spec in PUBLIC_DATASETS.items():
        pub_blocks.append(pub_npz[ds_key].astype(np.float32))
        for rec in anat_meta["image_records"][ds_key]:
            r_meta = rec["row"]["meta"]
            snippet = str(r_meta.get("title") or r_meta.get("text") or rec["row"].get("text_joined", ""))[:48]
            unlabeled_records.append(
                {
                    "domain": ds_key,
                    "label": spec["label"],
                    "image_path": _resolve_path(rec["image_path"]),
                    "meta_text": snippet,
                }
            )
    pub_all = np.concatenate(pub_blocks, axis=0).astype(np.float32)
    unlabeled_all = np.concatenate([unmasked_retail, pub_all], axis=0).astype(np.float32)
    unlabeled_meta_path.write_text(json.dumps(unlabeled_records, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Load labeled reference splits & encode baseline attribute pool
    ref_root = ROOT / "artifacts" / "mood_axis_alignment" / PROJECT_ID / "google"
    ref_groups = collect_references(ref_root)
    ref_emb, counts = load_or_embed(ref_root, ref_groups)
    blocks = []
    cursor = 0
    for cnt in counts:
        blocks.append(ref_emb[cursor : cursor + cnt].astype(np.float32))
        cursor += cnt
    splits_30 = _build_3way_splits(blocks)

    physical_27_texts = {
        m: [
            f"{sil} outfit in {fab} with {det}"
            for sil in EXAMPLE_ATTRIBUTE_SLOTS[m]["silhouette"]
            for fab in EXAMPLE_ATTRIBUTE_SLOTS[m]["fabric"]
            for det in EXAMPLE_ATTRIBUTE_SLOTS[m]["detail"]
        ]
        for m in MOODS
    }

    vocab = build_lexical_vocabulary()
    n_vocab = len(vocab)
    n_tpl = len(NEUTRAL_QUERY_TEMPLATES)
    n_frames = len(CARRIER_FRAMES)

    if lex_emb_path.exists():
        lex_npz = np.load(lex_emb_path)
        tpl_vecs = lex_npz["tpl_vecs"].astype(np.float32)
        base_carrier_vecs = lex_npz["base_carrier_vecs"].astype(np.float32)
        ins_carrier_vecs = lex_npz["ins_carrier_vecs"].astype(np.float32)
        phys_27_vecs = {m: lex_npz[f"phys27_{m}"].astype(np.float32) for m in MOODS}
    else:
        tpl_phrases = [tpl.format(term=entry["term"]) for entry in vocab for tpl in NEUTRAL_QUERY_TEMPLATES]
        ins_phrases = [f"{frame}, {entry['term']}" for entry in vocab for frame in CARRIER_FRAMES]
        enc = encode_prompt_groups(
            {"tpl": tpl_phrases, "base": list(CARRIER_FRAMES), "ins": ins_phrases, **physical_27_texts},
            model_id=MODEL_ID,
        )
        tpl_vecs = enc["tpl"].reshape(n_vocab, n_tpl, -1)
        base_carrier_vecs = enc["base"]
        ins_carrier_vecs = enc["ins"].reshape(n_vocab, n_frames, -1)
        phys_27_vecs = {m: enc[m].astype(np.float32) for m in MOODS}
        np.savez_compressed(
            lex_emb_path,
            tpl_vecs=tpl_vecs,
            base_carrier_vecs=base_carrier_vecs,
            ins_carrier_vecs=ins_carrier_vecs,
            **{f"phys27_{m}": phys_27_vecs[m] for m in MOODS},
        )

    query_vecs = l2_normalize(tpl_vecs.mean(axis=1))
    disp_k15 = visual_topk_dispersion(query_vecs, unlabeled_all, k=15)
    disp_k30 = visual_topk_dispersion(query_vecs, unlabeled_all, k=30)
    disp_k50 = visual_topk_dispersion(query_vecs, unlabeled_all, k=50)
    disp_ret_k30 = visual_topk_dispersion(query_vecs, unmasked_retail, k=30)
    disp_pub_k30 = visual_topk_dispersion(query_vecs, pub_all, k=30)
    np.savez_compressed(topk_path, topk_indices=disp_k30["topk_indices"].astype(np.int32), topk_sims=disp_k30["topk_sims"].astype(np.float32))

    all_public_rows = [r for k in PUBLIC_DATASETS for r in anat_meta["meta_samples"][k]]
    corpus_ent = subsampled_corpus_entropy(all_public_rows, {e["term_id"]: e["corpus_regex"] for e in vocab}, m_sub=12, n_boot=300, seed=42)

    term_records = evaluate_contextual_insertion_margins(vocab, base_carrier_vecs, ins_carrier_vecs, query_vecs, splits_30, phys_27_vecs, alpha=0.45)
    for i, rec in enumerate(term_records):
        c_st = corpus_ent[rec["term_id"]]
        rec["disp_k15"] = float(disp_k15["dispersion"][i])
        rec["disp_k30"] = float(disp_k30["dispersion"][i])
        rec["disp_k50"] = float(disp_k50["dispersion"][i])
        rec["sharpness_k30"] = float(disp_k30["sharpness"][i])
        rec["disp_retail_k30"] = float(disp_ret_k30["dispersion"][i])
        rec["disp_public_k30"] = float(disp_pub_k30["dispersion"][i])
        rec["corpus_doc_freq"] = float(c_st["doc_freq"])
        rec["corpus_subsampled_entropy"] = None if np.isnan(c_st["subsampled_entropy_bits"]) else float(c_st["subsampled_entropy_bits"])
        rec["corpus_eligible"] = bool(c_st["eligible"] >= 0.5)

    def _corr_for(subset: list[dict[str, Any]], x_key: str, y_key: str) -> dict[str, float]:
        xv = np.array([float(r[x_key]) for r in subset], dtype=np.float64)
        yv = np.array([float(r[y_key]) for r in subset], dtype=np.float64)
        return correlation_with_fixed_effects(xv, yv, [str(r["mood"]) for r in subset], n_perm=10000, n_boot=10000, seed=42)

    style_only = [r for r in term_records if r["tier"] == "style_tag"]
    phys_only = [r for r in term_records if r["tier"] == "physical_attr"]
    corpus_elig = [r for r in term_records if r["corpus_eligible"]]

    stats_suite = {
        "all_n85_disp30_vs_delta_margin": _corr_for(term_records, "disp_k30", "delta_margin_test"),
        "style_n40_disp30_vs_delta_margin": _corr_for(style_only, "disp_k30", "delta_margin_test"),
        "physical_n45_disp30_vs_delta_margin": _corr_for(phys_only, "disp_k30", "delta_margin_test"),
        "all_n85_sharpness30_vs_delta_margin": _corr_for(term_records, "sharpness_k30", "delta_margin_test"),
        "all_n85_sharpness30_vs_delta_acc": _corr_for(term_records, "sharpness_k30", "delta_acc_test"),
        "tier_gap_disp30": two_sample_style_vs_physical(term_records, "disp_k30"),
        "corpus_eligible_visual_vs_margin": _corr_for(corpus_elig, "disp_k30", "delta_margin_test"),
        "corpus_eligible_entropy_vs_margin": _corr_for(corpus_elig, "corpus_subsampled_entropy", "delta_margin_test"),
    }

    # Controlled label-free A/B benchmark: High-D30 vs Low-D30 style keywords appended to identical physical slots
    style_by_mood = {m: sorted([r for r in style_only if r["mood"] == m], key=lambda r: r["disp_k30"]) for m in MOODS}
    low_tags = {m: [r["term"] for r in style_by_mood[m][:3]] for m in MOODS}
    high_tags = {m: [r["term"] for r in style_by_mood[m][-3:]] for m in MOODS}
    low_texts = {m: [f"{b}, {t} style" for t in low_tags[m] for b in physical_27_texts[m]] for m in MOODS}
    high_texts = {m: [f"{b}, {t} style" for t in high_tags[m] for b in physical_27_texts[m]] for m in MOODS}
    enc_low = encode_prompt_groups(low_texts, model_id=MODEL_ID)
    enc_high = encode_prompt_groups(high_texts, model_id=MODEL_ID)

    arm_high = eval_prompt_pool_30seed("High-Dispersion Style Tags (Top-3)", enc_high, splits_30, unmasked_retail, alpha=0.45)
    arm_low = eval_prompt_pool_30seed("Low-Dispersion Style Tags (Bot-3)", enc_low, splits_30, unmasked_retail, alpha=0.45)

    sc0 = splits_30[0]
    np.savez_compressed(
        bases_path,
        low_disp_r04=combine_projector_basis(mood_subspace_basis(enc_low, PRIMARY_RANK), sc0["ref_basis"], PRIMARY_RANK, alpha=0.45).astype(np.float32),
        high_disp_r04=combine_projector_basis(mood_subspace_basis(enc_high, PRIMARY_RANK), sc0["ref_basis"], PRIMARY_RANK, alpha=0.45).astype(np.float32),
    )

    summary_path.write_text(
        json.dumps(
            {
                "n_terms": len(term_records),
                "n_unlabeled_images": int(len(unlabeled_all)),
                "terms": term_records,
                "stats": stats_suite,
                "ab_comparison": {"low_tags": low_tags, "high_tags": high_tags, "arms": [arm_high, arm_low]},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary_path


def build_notebook(out_dir: Path = OUT_DIR) -> Path:
    """Create the generic lexical-dispersion statistical verification notebook."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / "lexical_impact_report.ipynb"
    cells = [
        new_markdown_cell(
            r"""# 무드 어휘 시각 분산 · 돌출도 · 문맥 영향도 통계 검증 리포트 (`lexical_impact`)

비라벨 이미지 풀에서 측정한 Top-$K$ 시각 분산($D_K$)·배경 대비 돌출도(`Sharpness`)와, 8종 중립 문맥 삽입 전후의 Blind Test 타깃 마진 변화량($\Delta\text{Margin}$) 간 무드 고정효과 통제 편상관(`10,000회 순열검정`)을 검증합니다."""
        ),
        new_code_cell(
            """from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from IPython.display import HTML, display

ROOT = Path.cwd()
while not (ROOT / "experiments" / "mood_axis_alignment").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent

EXP_DIR = ROOT / "experiments" / "mood_axis_alignment"
OUT_DIR = ROOT / "artifacts" / "mood_axis_alignment" / "lexical_impact"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from protocol import MOODS, MOOD_KO

for fname in ("Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "DejaVu Sans"):
    if any(fname == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fname
        break
plt.rcParams["axes.unicode_minus"] = False

summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
terms = summary["terms"]
stats = summary["stats"]
print(f"Loaded lexical_impact summary: N={len(terms)} terms, {summary['n_unlabeled_images']} unlabeled images.")
"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))
mood_cols = {"minimal": "#3B6D9A", "street": "#E07A2F", "techwear": "#2F8F6B", "grunge": "#C44E52", "classic": "#7A5EA7"}
x_all = np.array([r["disp_k30"] for r in terms])
s_all = np.array([r["sharpness_k30"] for r in terms])
y_all = np.array([r["delta_margin_test"] * 1000.0 for r in terms])

ax = axes[0]
for m in MOODS:
    idx = [i for i, r in enumerate(terms) if r["mood"] == m]
    ax.scatter(x_all[idx], y_all[idx], color=mood_cols[m], label=MOOD_KO[m], alpha=0.82)
st_d = stats["all_n85_disp30_vs_delta_margin"]
ax.set_xlabel("Unlabeled Top-30 Visual Dispersion D_30")
ax.set_ylabel("Contextual Delta Margin (x1e-3)")
ax.set_title(f"A. Visual Dispersion D_30 (r_within={st_d['r_within']:+.3f}, p={st_d['perm_p_r_within']:.4f})")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.22)

ax = axes[1]
for m in MOODS:
    idx = [i for i, r in enumerate(terms) if r["mood"] == m]
    ax.scatter(s_all[idx], y_all[idx], color=mood_cols[m], label=MOOD_KO[m], alpha=0.82)
st_s = stats["all_n85_sharpness30_vs_delta_margin"]
ax.set_xlabel("Unlabeled Top-30 Sharpness (Top30 - Pool Mean)")
ax.set_ylabel("Contextual Delta Margin (x1e-3)")
ax.set_title(f"B. Retrieval Sharpness (r_within={st_s['r_within']:+.3f}, p={st_s['perm_p_r_within']:.4f})")
ax.grid(True, alpha=0.22)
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
    """Execute the notebook in-place with Jupyter nbconvert and export a standalone HTML report."""
    subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=300", str(nb_path)],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "--no-input", str(nb_path), "--output", html_path.name, "--output-dir", str(html_path.parent)],
        check=True,
    )


def main() -> None:
    run_experiment_and_cache(OUT_DIR)
    nb_path = build_notebook(OUT_DIR)
    execute_and_export(nb_path, OUT_DIR / "lexical_impact_report.html")


if __name__ == "__main__":
    main()
