"""Scatter plots of the five mood-score coordinates."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from protocol import MOOD_KO, MOODS

COLORS = {
    "minimal": "#3B6D9A",
    "street": "#E07A2F",
    "techwear": "#2F8F6B",
    "grunge": "#C44E52",
    "classic": "#7A5EA7",
}


def _font_name() -> str | None:
    for name in ("Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
        if any(name == font.name for font in font_manager.fontManager.ttflist):
            return name
    return None


def _limits(retail: np.ndarray, google: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    both = np.concatenate([retail, google], axis=0) if google.size else retail
    low = both.min(axis=0)
    high = both.max(axis=0)
    pad = np.maximum((high - low) * 0.08, 1e-3)
    return low - pad, high + pad


def _principal_plane(retail: np.ndarray, google: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = retail.mean(axis=0)
    centered = retail - center
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T
    retail_xy = centered @ basis
    google_xy = (google - center) @ basis if google.size else np.zeros((0, 2), np.float32)
    variance = singular**2
    share = variance[:2] / max(float(variance.sum()), 1e-12)
    return retail_xy, google_xy, share


def write_alignment_plots(
    retail: np.ndarray,
    google: np.ndarray,
    counts: list[int],
    folder: Path,
    retail_xy: np.ndarray | None = None,
    google_xy: np.ndarray | None = None,
) -> dict[str, str]:
    """Write the shared-subspace plane, a 5×5 score scatter matrix, and standardized 1D distributions."""
    folder.mkdir(parents=True, exist_ok=True)
    font = _font_name()
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False
    labels = [MOOD_KO[mood] for mood in MOODS]
    low, high = _limits(retail, google)
    _write_plane(retail, google, counts, folder / "score_plane.png", retail_xy, google_xy)
    _write_pairs(retail, google, counts, folder / "axis_pairs.png", labels, low, high)
    _write_distributions(retail, google, counts, folder / "score_distributions.png", labels)
    plt.close("all")
    return {
        "plane": "plots/score_plane.png",
        "pairs": "plots/axis_pairs.png",
        "distributions": "plots/score_distributions.png",
    }


def _write_plane(
    retail: np.ndarray,
    google: np.ndarray,
    counts: list[int],
    path: Path,
    retail_xy: np.ndarray | None = None,
    google_xy: np.ndarray | None = None,
) -> None:
    if retail_xy is None:
        retail_xy, google_xy, share = _principal_plane(retail, google)
        xlabel = f"1축  {share[0] * 100:.1f}%"
        ylabel = f"2축  {share[1] * 100:.1f}%"
        title = "다섯 점수 좌표의 주평면"
    else:
        xlabel = "기저 1"
        ylabel = "기저 2"
        title = "무드 부분공간의 첫 두 방향"
    pred = retail.argmax(axis=1)
    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    for index, mood in enumerate(MOODS):
        mask = pred == index
        ax.scatter(
            retail_xy[mask, 0],
            retail_xy[mask, 1],
            s=10,
            c=COLORS[mood],
            alpha=0.45,
            linewidths=0,
            label=f"상품 · {MOOD_KO[mood]}",
        )
    cursor = 0
    for index, mood in enumerate(MOODS):
        block = google_xy[cursor : cursor + counts[index]]
        cursor += counts[index]
        if block.shape[0] == 0:
            continue
        ax.scatter(
            block[:, 0],
            block[:, 1],
            s=36,
            c=COLORS[mood],
            marker="^",
            edgecolors="#111111",
            linewidths=0.4,
            label=f"ref · {MOOD_KO[mood]}",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color="#bbbbbb", lw=0.6)
    ax.axvline(0, color="#bbbbbb", lw=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _write_pairs(
    retail: np.ndarray,
    google: np.ndarray,
    counts: list[int],
    path: Path,
    labels: list[str],
    low: np.ndarray,
    high: np.ndarray,
) -> None:
    pred = retail.argmax(axis=1)
    fig, axes = plt.subplots(5, 5, figsize=(13.5, 13.5), sharex="col")
    for row in range(5):
        for col in range(5):
            ax = axes[row, col]
            if row == col:
                # Diagonal: Clean label card, NO histogram (moved to Section 9.3)
                ax.set_facecolor("#f8f9fa")
                for spine in ax.spines.values():
                    spine.set_color("#dadce0")
                    spine.set_linewidth(1.0)
                ax.set_xticks([])
                ax.set_yticks([])
                m_name = labels[row]
                count = int((pred == row).sum())
                pct = count / len(retail) * 100
                color = COLORS[MOODS[row]]
                ax.text(
                    0.5,
                    0.56,
                    m_name,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=12,
                    fontweight="bold",
                    color=color,
                )
                ax.text(
                    0.5,
                    0.36,
                    f"{count:,}개 ({pct:.1f}%)",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    color="#5f6368",
                )
            else:
                for index, mood in enumerate(MOODS):
                    mask = pred == index
                    ax.scatter(
                        retail[mask, col],
                        retail[mask, row],
                        s=5,
                        c=COLORS[mood],
                        alpha=0.28,
                        linewidths=0,
                    )
                cursor = 0
                for index, mood in enumerate(MOODS):
                    block = google[cursor : cursor + counts[index]] if google.size else np.zeros((0, 5))
                    cursor += counts[index]
                    if block.shape[0] == 0:
                        continue
                    ax.scatter(
                        block[:, col],
                        block[:, row],
                        s=16,
                        c=COLORS[mood],
                        marker="^",
                        edgecolors="#111111",
                        linewidths=0.25,
                    )
                ax.set_xlim(low[col], high[col])
                ax.set_ylim(low[row], high[row])
            if row == 4:
                ax.set_xlabel(labels[col], fontsize=9, fontweight="bold")
            if col == 0 and row != col:
                ax.set_ylabel(labels[row], fontsize=9, fontweight="bold")
            ax.tick_params(labelsize=7)
    fig.suptitle("5×5 무드 축 상호 쌍별 산점도 (대각선: 축 레이블 및 상품 수)", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _write_distributions(
    retail: np.ndarray,
    google: np.ndarray,
    counts: list[int],
    path: Path,
    labels: list[str],
) -> None:
    """Stacked smooth density curves with Y-axis focused on separating competitor distributions."""
    from scipy.stats import gaussian_kde

    pred = retail.argmax(axis=1)
    fig, axes = plt.subplots(5, 1, figsize=(10.5, 13.5), sharex=True, sharey=True)
    x_eval = np.linspace(-0.45, 1.0, 350)
    y_max = 2.5

    cursor = 0
    google_means = np.zeros(5)
    if google.size:
        for g_idx, _ in enumerate(MOODS):
            n = counts[g_idx] if g_idx < len(counts) else 0
            block = google[cursor : cursor + n]
            cursor += n
            if block.shape[0] > 0:
                google_means[g_idx] = block[:, g_idx].mean()

    for target_axis, target_m in enumerate(MOODS):
        ax = axes[target_axis]
        target_name = labels[target_axis]
        target_color = COLORS[target_m]

        ax.set_facecolor("#ffffff")

        # 1. Other mood clusters (amplified vertically by 2x for clear separation)
        for group_idx, group_m in enumerate(MOODS):
            if group_idx == target_axis:
                continue
            mask = pred == group_idx
            group_scores = retail[mask, target_axis]
            if group_scores.size > 2 and np.std(group_scores) > 1e-4:
                kde = gaussian_kde(group_scores, bw_method=0.22)
                density = kde(x_eval)
                ax.plot(
                    x_eval,
                    density,
                    color=COLORS[group_m],
                    lw=1.8,
                    alpha=0.75,
                    label=labels[group_idx].split("/")[0].strip(),
                    zorder=3,
                )

        # 2. Target mood cluster (soars past the ceiling to highlight overwhelming density)
        own_mask = pred == target_axis
        own_scores = retail[own_mask, target_axis]
        if own_scores.size > 2 and np.std(own_scores) > 1e-4:
            own_kde = gaussian_kde(own_scores, bw_method=0.22)
            own_density = own_kde(x_eval)
        else:
            own_density = np.zeros_like(x_eval)

        own_peak = own_density.max()
        ax.fill_between(x_eval, 0, own_density, color=target_color, alpha=0.20, zorder=2)
        ax.plot(
            x_eval,
            own_density,
            color=target_color,
            lw=2.8,
            label=f"★ {target_name.split('/')[0].strip()} (주 무드, 정상 H={own_peak:.1f})",
            zorder=4,
        )

        # 3. Google reference line (quiet anchor reaching through ceiling)
        if google.size:
            ref_val = google_means[target_axis]
            ax.axvline(ref_val, color="#80868b", linestyle="--", lw=1.2, alpha=0.6, zorder=1)
            ax.text(
                ref_val,
                y_max * 0.92,
                f"외부 참조 ({ref_val:+.2f})",
                color="#5f6368",
                fontsize=8.5,
                ha="center",
                va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff", edgecolor="#dadce0", lw=0.6, alpha=0.85),
                zorder=5,
            )

        ax.set_ylabel("확률 밀도 (Density)", fontsize=9.5, fontweight="bold", color="#3c4043")
        ax.text(
            0.015,
            0.84,
            f"[{target_name} 축]",
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            color=target_color,
        )
        
        ax.set_xlim(-0.45, 1.0)
        ax.set_ylim(0, y_max)
        ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        
        # Horizontal rules at 0.5, 1.0, 1.5, 2.0, 2.5 make vertical height differences instantly readable
        ax.grid(axis="y", linestyle="-", alpha=0.18, color="#000000")
        ax.grid(axis="x", linestyle=":", alpha=0.15, color="#000000")

        for spine in ax.spines.values():
            spine.set_color("#dadce0")
            spine.set_linewidth(0.8)

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0.14, 1.01),
            ncol=5,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#e0e0e0",
            framealpha=0.9,
            fontsize=8.5,
        )

    axes[-1].set_xlabel("투영 코사인 점수 (Projected Cosine Score, $s_m$)", fontsize=11, fontweight="bold", color="#202124")
    fig.suptitle(
        "5대 무드 축별 점수 분포 밀도 곡선",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
        color="#202124",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def write_optimization_plots(opt_summary: dict, folder: Path) -> dict[str, str]:
    """Generate scaling, 2D joint grid heatmap, data-purity/Track 4-A, and alpha sweep figures."""
    folder.mkdir(parents=True, exist_ok=True)
    font = _font_name()
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False

    paths = {
        "scaling": folder / "scaling_curves.png",
        "heatmap": folder / "joint_grid_heatmap.png",
        "purity": folder / "purity_comparison.png",
        "alpha": folder / "alpha_sweep.png",
    }
    _write_scaling_plot(opt_summary["exp1_img_scaling"], opt_summary["exp1_txt_scaling"], paths["scaling"])
    _write_joint_grid_heatmap(opt_summary["exp1_joint_grid"], paths["heatmap"])
    _write_purity_plot(
        opt_summary["exp2_img_purity_n20"],
        opt_summary["exp2_img_purity_n200"],
        opt_summary["exp2_prompt_sets"],
        paths["purity"],
    )
    _write_alpha_sweep_plot(
        opt_summary["exp3_alpha_sweep"],
        opt_summary["exp3_alpha_by_scale"],
        paths["alpha"],
    )
    return {key: f"{folder.name}/{value.name}" for key, value in paths.items()}


def _style_opt_axis(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="-", alpha=0.18, color="#000000")
    for spine in ax.spines.values():
        spine.set_color("#dadce0")
        spine.set_linewidth(0.8)


def _write_scaling_plot(img_rows: list[dict], txt_rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)

    # Panel A: N_img scaling (2 -> 200)
    ax = axes[0]
    xs = np.array([row["n_img"] for row in img_rows], dtype=float)
    xpos = np.arange(len(xs))
    comb_best = np.array([row["comb_best_txt_mean"] * 100 for row in img_rows])
    comb_best_s = np.array([row["comb_best_txt_std"] * 100 for row in img_rows])
    comb_orig = np.array([row["comb_mean"] * 100 for row in img_rows])
    ref_m = np.array([row["ref_basis_mean"] * 100 for row in img_rows])
    ref_s = np.array([row["ref_basis_std"] * 100 for row in img_rows])

    ax.plot(xpos, comb_best, "o-", color="#1a73e8", linewidth=2.4, label="결합 기저 + 최적 마진 문장 (30-Seed)")
    ax.fill_between(xpos, comb_best - comb_best_s, comb_best + comb_best_s, color="#1a73e8", alpha=0.14)
    ax.plot(xpos, comb_orig, "s--", color="#0d652d", linewidth=1.8, markersize=4.5, label="결합 기저 + 원본 120 (30-Seed)")
    ax.plot(xpos, ref_m, "^-", color="#e37400", linewidth=2.0, markersize=5.0, label="참조 전용 기저 (30-Seed)")
    ax.fill_between(xpos, ref_m - ref_s, ref_m + ref_s, color="#e37400", alpha=0.10)
    ax.axvline(xpos[list(xs).index(20)] if 20 in xs else 5, color="#5f6368", linestyle=":", linewidth=1.2, label="기존 v1 상한 ($N_{\\mathrm{img}}=20$)")
    ax.set_title("A. 대규모 참조 이미지 수($N_{\\mathrm{img}}: 2 \\to 200$) 누적 수렴 곡선", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("학습 참조 이미지 수 / 무드 ($N_{\\mathrm{img}}$, Nested 누적)", fontsize=10.2)
    ax.set_ylabel("미학습 Holdout (250장/시드) 정확도 (%)", fontsize=10.5)
    ax.set_xticks(xpos)
    ax.set_xticklabels([str(int(v)) for v in xs], fontsize=8.8)
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.92)
    _style_opt_axis(ax)

    # Panel B: N_txt margin-ranked scaling (2 -> 48)
    ax = axes[1]
    txs = np.array([row["n_txt"] for row in txt_rows], dtype=float)
    txpos = np.arange(len(txs))
    c200 = np.array([row["comb_200_mean"] * 100 for row in txt_rows])
    c200_s = np.array([row["comb_200_std"] * 100 for row in txt_rows])
    c20 = np.array([row["comb_20_mean"] * 100 for row in txt_rows])
    txt_m = np.array([row["txt_basis_mean"] * 100 for row in txt_rows])
    txt_s = np.array([row["txt_basis_std"] * 100 for row in txt_rows])

    ax.plot(txpos, c200, "o-", color="#1a73e8", linewidth=2.4, label="결합 기저 ($N_{\\mathrm{img}}=200$, 30-Seed)")
    ax.fill_between(txpos, c200 - c200_s, c200 + c200_s, color="#1a73e8", alpha=0.14)
    ax.plot(txpos, c20, "s--", color="#7a5ea7", linewidth=1.8, markersize=4.5, label="결합 기저 ($N_{\\mathrm{img}}=20$, 30-Seed)")
    ax.plot(txpos, txt_m, "^-", color="#0d652d", linewidth=2.0, markersize=5.0, label="텍스트 기저 단독 + 참조 중심 ($N_{\\mathrm{img}}=200$)")
    ax.fill_between(txpos, txt_m - txt_s, txt_m + txt_s, color="#0d652d", alpha=0.10)
    peak_t = int(np.argmax(c200))
    ax.scatter([txpos[peak_t]], [c200[peak_t]], s=95, color="#f9ab00", edgecolor="#202124", zorder=6)
    ax.annotate(
        f"정점 $N_{{\\mathrm{{txt}}}}={int(txs[peak_t])}$ ({c200[peak_t]:.2f}%)",
        xy=(txpos[peak_t], c200[peak_t]),
        xytext=(min(len(txs) - 3.5, txpos[peak_t] + 0.7), c200[peak_t] + 1.5),
        arrowprops={"arrowstyle": "->", "color": "#202124", "lw": 1.0},
        fontsize=8.6,
        fontweight="bold",
    )
    ax.set_title("B. 마진 상위 텍스트 프롬프트 수($N_{\\mathrm{txt}}: 2 \\to 48$) 누적 곡선", fontsize=11.3, fontweight="bold")
    ax.set_xlabel("마진 상위 프롬프트 수 / 무드 ($N_{\\mathrm{txt}}$, 240문장 풀 누적)", fontsize=10.2)
    ax.set_xticks(txpos)
    ax.set_xticklabels([str(int(v)) for v in txs], fontsize=8.8)
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.92)
    _style_opt_axis(ax)

    fig.suptitle("실험 1 (30-Seed, 1,250장): 표본 모수 확장 및 수렴(Plateau) 분석", fontsize=13.2, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_joint_grid_heatmap(grid: dict, path: Path) -> None:
    mat = np.asarray(grid["opt_alpha_matrix"], dtype=float) * 100.0
    img_counts = grid["img_counts"]
    txt_counts = grid["txt_counts"]
    best_3d = grid["best_3d"]

    fig, ax = plt.subplots(figsize=(12.2, 6.8))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=float(np.percentile(mat, 5)), vmax=float(mat.max() + 0.3))
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("30-Seed 평균 Holdout 정확도 (%)", fontsize=10)

    mid_val = 0.5 * (float(mat.max()) + float(np.percentile(mat, 10)))
    best_i = img_counts.index(best_3d["n_img"])
    best_j = txt_counts.index(best_3d["n_txt"])

    for i in range(len(img_counts)):
        row_best_j = int(np.argmax(mat[i]))
        for j in range(len(txt_counts)):
            val = mat[i, j]
            color = "#ffffff" if val >= mid_val else "#202124"
            weight = "bold" if (j == row_best_j or (i == best_i and j == best_j)) else "normal"
            label = f"{val:.1f}"
            if i == best_i and j == best_j:
                label = f"★ {val:.2f}"
            elif j == row_best_j:
                label = f"[{val:.1f}]"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=8.3, fontweight=weight)

    ax.set_xticks(np.arange(len(txt_counts)))
    ax.set_xticklabels([f"{nt}문장" for nt in txt_counts], fontsize=9.2)
    ax.set_yticks(np.arange(len(img_counts)))
    ax.set_yticklabels([f"{ni}장" for ni in img_counts], fontsize=9.2)
    ax.set_xlabel("무드당 마진 상위 프롬프트 수 ($N_{\\mathrm{txt}}$)  ·  [괄호] = 해당 이미지 규모 내 최고 문장 수", fontsize=10.5)
    ax.set_ylabel("무드당 학습 참조 이미지 수 ($N_{\\mathrm{img}}$)", fontsize=10.5)
    ax.set_title(
        f"2D 교차 그리드 ($N_{{\\mathrm{{img}}}} \\times N_{{\\mathrm{{txt}}}}$) 정확도 히트맵  "
        f"(최적 $\\alpha^*={best_3d['alpha']:.2f}$ · 전역 최고점 ★: $N_{{\\mathrm{{img}}}}={best_3d['n_img']}, N_{{\\mathrm{{txt}}}}={best_3d['n_txt']}$ → {best_3d['mean']*100:.2f}%)",
        fontsize=11.8,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_purity_plot(
    img_n20: list[dict],
    img_n200: list[dict],
    prompt_rows: list[dict],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), sharey=True)

    # Panel A: Small-N (20) vs Large-N (200) Reference Purity
    ax = axes[0]
    labels = [row["label"] for row in img_n200]
    m20 = np.array([row["mean"] * 100 for row in img_n20])
    s20 = np.array([row["std"] * 100 for row in img_n20])
    m200 = np.array([row["mean"] * 100 for row in img_n200])
    s200 = np.array([row["std"] * 100 for row in img_n200])
    xpos = np.arange(len(labels))
    w = 0.37
    ax.bar(xpos - w / 2, m200, w, yerr=s200, capsize=3, color="#1a73e8", alpha=0.88, label="대표본 $N_{\\mathrm{img}}=200$ (30-Seed)")
    ax.bar(xpos + w / 2, m20, w, yerr=s20, capsize=3, color="#e37400", alpha=0.78, label="소표본 $N_{\\mathrm{img}}=20$ (30-Seed)")
    ax.axhline(m200[0], color="#1a73e8", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.axhline(m20[0], color="#e37400", linestyle=":", linewidth=1.2, alpha=0.8)
    for idx, val in enumerate(m200):
        ax.text(idx - w / 2, val + s200[idx] + 0.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1557b0")
    for idx, val in enumerate(m20):
        ax.text(idx + w / 2, val + s20[idx] + 0.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#b06000")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.6)
    ax.set_ylabel("미학습 Holdout (250장/시드) 정확도 (%)", fontsize=10.5)
    ax.set_title("A. 표본 크기($N=20$ vs $200$)에 따른 Hard Pruning·Soft 정제 비교", fontsize=11.0, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.4, framealpha=0.92)
    _style_opt_axis(ax)

    # Panel B: Track 4-A Prompt Archetypes & Top-Margin Subsets
    ax = axes[1]
    plabels = [row["label"] for row in prompt_rows]
    p_comb = np.array([row["comb_200_mean"] * 100 for row in prompt_rows])
    p_comb_s = np.array([row["comb_200_std"] * 100 for row in prompt_rows])
    p_txt = np.array([row["txt_mean"] * 100 for row in prompt_rows])
    px = np.arange(len(plabels))
    ax.bar(px - w / 2, p_comb, w, yerr=p_comb_s, capsize=3, color="#1a73e8", alpha=0.88, label="결합 기저 ($N_{\\mathrm{img}}=200, \\alpha=0.50$)")
    ax.bar(px + w / 2, p_txt, w, color="#0d652d", alpha=0.80, label="텍스트 기저 단독 (30-Seed)")
    for idx, val in enumerate(p_comb):
        ax.text(idx - w / 2, val + p_comb_s[idx] + 0.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1557b0")
    for idx, val in enumerate(p_txt):
        ax.text(idx + w / 2, val + 0.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#0d652d")
    ax.set_xticks(px)
    ax.set_xticklabels(plabels, rotation=24, ha="right", fontsize=8.4)
    ax.set_title("B. Track 4-A: 프롬프트 구문 4유형 및 마진 선별 성능 비교", fontsize=11.0, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.4, framealpha=0.92)
    _style_opt_axis(ax)

    ylim_low = max(40.0, float(min(m20.min(), p_txt.min()) - 4.0))
    ylim_high = min(92.0, float(max((m200 + s200).max(), (p_comb + p_comb_s).max()) + 4.5))
    axes[0].set_ylim(ylim_low, ylim_high)
    fig.suptitle("실험 2 (30-Seed, 1,250장): 데이터 순도 정제 및 Track 4-A 프롬프트 구문 품질 검증", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_alpha_sweep_plot(alpha_rows: list[dict], scale_rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    alphas = np.array([row["alpha"] for row in alpha_rows], dtype=float)
    orig_m = np.array([row["orig_raw_mean"] * 100 for row in alpha_rows])
    cont_m = np.array([row["contrast_raw_mean"] * 100 for row in alpha_rows])
    posm_m = np.array([row["posmorph_raw_mean"] * 100 for row in alpha_rows])
    best_m = np.array([row["best_txt_raw_mean"] * 100 for row in alpha_rows])
    best_s = np.array([row["best_txt_raw_std"] * 100 for row in alpha_rows])

    # Panel A: Multi-prompt & scale alpha sweep
    ax = axes[0]
    ax.plot(alphas, best_m, "o-", color="#1a73e8", linewidth=2.4, label="최적 정예 프롬프트 ($N_{\\mathrm{img}}=200$)")
    ax.fill_between(alphas, best_m - best_s, best_m + best_s, color="#1a73e8", alpha=0.14)
    ax.plot(alphas, cont_m, "^-", color="#0d652d", linewidth=1.9, markersize=4.8, label="Type C: 대조 프롬프트 60 ($N_{\\mathrm{img}}=200$)")
    ax.plot(alphas, posm_m, "D-", color="#7a5ea7", linewidth=1.9, markersize=4.5, label="Type D: 순수 긍정 형태소 60 ($N_{\\mathrm{img}}=200$)")
    ax.plot(alphas, orig_m, "s--", color="#e37400", linewidth=1.7, markersize=4.2, label="원본 120 프롬프트 ($N_{\\mathrm{img}}=200$)")
    ax.axvline(0.50, color="#c5221f", linestyle="--", linewidth=1.2, label="$\\alpha=0.50$ 대칭 경계")
    b_idx = int(np.argmax(best_m))
    ax.scatter([alphas[b_idx]], [best_m[b_idx]], s=110, color="#f9ab00", edgecolor="#202124", zorder=6)
    ax.annotate(
        f"최적 $\\alpha^*={alphas[b_idx]:.2f}$ ({best_m[b_idx]:.2f}%)",
        xy=(alphas[b_idx], best_m[b_idx]),
        xytext=(max(0.06, alphas[b_idx] - 0.16), best_m[b_idx] + 1.4),
        arrowprops={"arrowstyle": "->", "color": "#202124", "lw": 1.1},
        fontsize=9,
        fontweight="bold",
    )
    ax.set_title("A. 프롬프트 유형별 정밀 $\\alpha$ 스윕 ($M(\\alpha)=\\alpha P_{\\mathrm{text}}+(1-\\alpha)P_{\\mathrm{ref}}$)", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("텍스트 투영 가중치 $\\alpha$ (0.0=참조 전용 $\\longleftrightarrow$ 1.0=텍스트 전용)", fontsize=10.0)
    ax.set_ylabel("미학습 Holdout (250장/시드) 정확도 (%)", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.2, framealpha=0.92)
    _style_opt_axis(ax)

    # Panel B: Per-mood trade-off + inset summary of alpha* vs scale
    ax = axes[1]
    for mood in MOODS:
        vals = np.array([row["per_mood_best"][mood] * 100 for row in alpha_rows])
        ax.plot(alphas, vals, "o-", color=COLORS[mood], linewidth=2.0, markersize=4.0, label=MOOD_KO[mood])
    ax.axvline(0.50, color="#c5221f", linestyle="--", linewidth=1.2, label="$\\alpha=0.50$ 전이점")
    scale_note = "표본 규모별 $\\alpha^*$ 이동: " + ", ".join(
        f"N={r['n_img']}→$\\alpha^*$={r['best_alpha']:.2f}" for r in scale_rows
    )
    ax.set_title("B. 5대 무드별 복원 정확도 트레이드오프 (최적 정예 프롬프트)", fontsize=11.0, fontweight="bold")
    ax.set_xlabel(f"텍스트 투영 가중치 $\\alpha$  ({scale_note})", fontsize=9.2)
    ax.set_ylabel("무드별 Holdout 정확도 (%, 30-Seed 평균)", fontsize=10.5)
    ax.legend(loc="lower left", ncol=2, fontsize=8.3, framealpha=0.92)
    _style_opt_axis(ax)

    fig.suptitle("실험 3 (30-Seed, 1,250장): 가중치 $\\alpha^*$ 정밀 최적화 및 무드별 상전이 분석", fontsize=13.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_prompt_opt_plots(summary: dict, folder: Path) -> dict[str, str]:
    """Generate Track 4-B factor sensitivity, Pareto frontier, generation progression, and anchor plots."""
    folder.mkdir(parents=True, exist_ok=True)
    font = _font_name()
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False

    paths = {
        "factor_sensitivity": folder / "factor_sensitivity.png",
        "pareto_frontier": folder / "pareto_frontier.png",
        "generation_progression": folder / "generation_progression.png",
        "token_anchor": folder / "token_length_and_anchor.png",
    }
    _write_factor_sensitivity_plot(summary["factorial_sensitivity"], paths["factor_sensitivity"])
    _write_pareto_frontier_plot(summary["pareto_frontier"], summary["baseline_ref"], paths["pareto_frontier"])
    _write_generation_progression_plot(summary["generation_comparison"], summary["selected_optimal"], paths["generation_progression"])
    _write_anchor_plot(summary["factorial_sensitivity"], paths["token_anchor"])
    return {key: f"{folder.name}/{value.name}" for key, value in paths.items()}


def _write_factor_sensitivity_plot(sens: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: ANOVA eta^2 across 5 factors
    ax = axes[0]
    factor_labels = [
        ("detail", "디테일·부자재\n(Detail)"),
        ("fabric", "원단·질감\n(Fabric)"),
        ("silhouette", "실루엣·핏\n(Silhouette)"),
        ("mood_anchor", "무드명 명시\n(Anchor)"),
        ("template", "문장 템플릿\n(Template)"),
    ]
    mean_eta = sens["mean_eta2"]
    ordered = sorted(factor_labels, key=lambda x: mean_eta[x[0]], reverse=True)
    xs = np.arange(len(ordered))
    vals = [mean_eta[k] * 100 for k, _ in ordered]
    bar_colors = ["#1a73e8", "#0d652d", "#e37400", "#7a5ea7", "#5f6368"]
    ax.bar(xs, vals, color=bar_colors, alpha=0.86, width=0.58)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in ordered], fontsize=9.2)
    ax.set_ylabel("무드 내 시각 정렬 마진 분산 설명력 ($\\eta^2$, %)", fontsize=10.2)
    ax.set_title("A. 540개 직교 슬롯의 어휘 요인별 민감도 ($\\eta^2$)", fontsize=11.2, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.18 + 2.0)
    _style_opt_axis(ax)

    # Panel B: Top 5 vs Bottom 5 factor levels (delta vs mood mean)
    ax = axes[1]
    top5 = sens["top_levels"][:5]
    bot5 = sens["bottom_levels"][:5][::-1]
    items = bot5 + top5
    ylabels = [f"[{MOOD_KO[r['mood']].split('/')[0].strip()}] {r['level'][:32]}" for r in items]
    deltas = [r["delta_vs_mood_mean"] * 1000 for r in items]
    colors = ["#c5221f" if d < 0 else "#1a73e8" for d in deltas]
    ypos = np.arange(len(items))
    ax.barh(ypos, deltas, color=colors, alpha=0.84, height=0.65)
    ax.axvline(0.0, color="#202124", linewidth=1.0)
    for i, d in enumerate(deltas):
        offset = 0.35 if d >= 0 else -0.35
        ha = "left" if d >= 0 else "right"
        ax.text(d + offset, i, f"{d:+.1f}", va="center", ha=ha, fontsize=8.0, fontweight="bold")
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=8.3)
    ax.set_xlabel("해당 무드 평균 대비 시각 마진 편차 ($\\times 10^{-3}$)", fontsize=10.0)
    ax.set_title("B. 시각 정렬 기여도 상위 5 vs 하위 5 어휘 요소", fontsize=11.2, fontweight="bold")
    pad = max(abs(min(deltas)), abs(max(deltas))) * 0.22 + 1.0
    ax.set_xlim(min(deltas) - pad, max(deltas) + pad)
    _style_opt_axis(ax)

    fig.suptitle("Track 4-B 실험 1: 어휘·구문 요인별 FashionSigLIP 민감도 분해 (540문장 직교 설계)", fontsize=12.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_pareto_frontier_plot(pareto_rows: list[dict], baseline: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2))

    # Panel A: Blind Test Accuracy vs Test r_opp
    ax = axes[0]
    for alpha_val, color, marker in ((0.40, "#1a73e8", "o"), (0.45, "#0d652d", "^"), (0.50, "#7a5ea7", "s")):
        sub = sorted([r for r in pareto_rows if abs(r["alpha"] - alpha_val) < 1e-6], key=lambda x: x["lam"])
        if not sub:
            continue
        xs = [r["test_r_opp_mean"] for r in sub]
        ys = [r["test_acc_mean"] * 100 for r in sub]
        ax.plot(xs, ys, f"{marker}-", color=color, linewidth=2.0, markersize=6.5, label=f"Pareto 탐색 ($\\alpha={alpha_val:.2f}$)")
        for r in sub:
            ax.annotate(f"λ={r['lam']:.2f}", (r["test_r_opp_mean"], r["test_acc_mean"] * 100), textcoords="offset points", xytext=(5, 4), fontsize=7.6)

    ax.scatter([baseline["test_r_opp_mean"]], [baseline["test_acc_mean"] * 100], s=130, color="#f9ab00", edgecolor="#202124", marker="*", zorder=7, label=f"v2 기준선 (Type C, α=0.40)")
    ax.set_xlabel("블라인드 Test 대척 상관 $r_{\\mathrm{opp}}$ (좌측 음수일수록 대척성 강함 $\\longleftarrow$)", fontsize=9.8)
    ax.set_ylabel("30-Seed 블라인드 Test 정확도 (%)", fontsize=10.2)
    ax.set_title("A. Test 정확도 vs Test 대척성($r_{\\mathrm{opp}}$) 파레토 프론티어", fontsize=11.0, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2, framealpha=0.92)
    _style_opt_axis(ax)

    # Panel B: Blind Test Accuracy vs Retail 1,995 r_opp
    ax = axes[1]
    for alpha_val, color, marker in ((0.40, "#1a73e8", "o"), (0.45, "#0d652d", "^"), (0.50, "#7a5ea7", "s")):
        sub = sorted([r for r in pareto_rows if abs(r["alpha"] - alpha_val) < 1e-6], key=lambda x: x["lam"])
        if not sub:
            continue
        xs = [r["retail_r_opp"] for r in sub]
        ys = [r["test_acc_mean"] * 100 for r in sub]
        ax.plot(xs, ys, f"{marker}-", color=color, linewidth=2.0, markersize=6.5, label=f"$\\alpha={alpha_val:.2f}$")
        for r in sub:
            ax.annotate(f"λ={r['lam']:.2f}", (r["retail_r_opp"], r["test_acc_mean"] * 100), textcoords="offset points", xytext=(5, 4), fontsize=7.6)

    ax.scatter([baseline["retail_r_opp"]], [baseline["test_acc_mean"] * 100], s=130, color="#f9ab00", edgecolor="#202124", marker="*", zorder=7, label="v2 기준선")
    ax.axvline(0.0, color="#c5221f", linestyle=":", linewidth=1.2, label="$r_{\\mathrm{opp}}=0$ 경계")
    ax.set_xlabel("Retail 1,995장 대척 상관 $r_{\\mathrm{opp}}$ (좌측 음수일수록 대척 구조 우수 $\\longleftarrow$)", fontsize=9.8)
    ax.set_ylabel("30-Seed 블라인드 Test 정확도 (%)", fontsize=10.2)
    ax.set_title("B. Test 정확도 vs Retail 1,995 대척성 전이(Transfer) 파레토", fontsize=11.0, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2, framealpha=0.92)
    _style_opt_axis(ax)

    fig.suptitle("Track 4-B 실험 2: Val 다중 목적 탐색 (Acc - λ·r_opp) 파레토 프론티어", fontsize=12.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_generation_progression_plot(gen_rows: list[dict], opt_row: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Generation progression (combined vs text-only)
    ax = axes[0]
    labels = [r["label"] for r in gen_rows] + [f"Pareto 최적\n(λ={opt_row['lam']:.2f}, α={opt_row['alpha']:.2f})"]
    comb_vals = [r["comb_test_mean"] * 100 for r in gen_rows] + [opt_row["test_acc_mean"] * 100]
    comb_stds = [r["comb_test_std"] * 100 for r in gen_rows] + [opt_row["test_acc_std"] * 100]
    txt_vals = [r["txt_only_mean"] * 100 for r in gen_rows] + [opt_row["txt_only_mean"] * 100]
    xpos = np.arange(len(labels))
    w = 0.36
    ax.bar(xpos - w / 2, comb_vals, w, yerr=comb_stds, capsize=3, color="#1a73e8", alpha=0.86, label="결합 기저 Test 정확도 (30-Seed)")
    ax.bar(xpos + w / 2, txt_vals, w, color="#0d652d", alpha=0.80, label="텍스트 단독 기저 Test 정확도")
    for i, v in enumerate(comb_vals):
        ax.text(i - w / 2, v + comb_stds[i] + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1557b0")
    for i, v in enumerate(txt_vals):
        ax.text(i + w / 2, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#0d652d")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.2)
    ax.set_ylabel("30-Seed 블라인드 Test (250장/시드) 정확도 (%)", fontsize=10.0)
    ax.set_title("A. 프롬프트 세대 진화(Gen 0 → Gen 1 → Gen 2 → Pareto) 성능 비교", fontsize=11.0, fontweight="bold")
    ax.set_ylim(max(45.0, min(txt_vals) - 5.0), max(comb_vals) + max(comb_stds) + 4.5)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
    _style_opt_axis(ax)

    # Panel B: Per-mood comparison across key stages
    ax = axes[1]
    stage_rows = [gen_rows[0], gen_rows[2], gen_rows[3]]
    stage_names = ["Gen 0 (원본 120)", "Gen 1-C (v2 대조 60)", "Gen 2 (경계 타겟 120)"]
    mx = np.arange(len(MOODS))
    bw = 0.20
    for s_i, (s_row, s_lbl, col) in enumerate(zip(stage_rows, stage_names, ("#5f6368", "#e37400", "#0d652d"))):
        vals = [s_row["per_mood_test"][m] * 100 for m in MOODS]
        ax.bar(mx + (s_i - 1.5) * bw, vals, bw, color=col, alpha=0.84, label=s_lbl)
    opt_vals = [opt_row["per_mood_test"][m] * 100 for m in MOODS]
    ax.bar(mx + 1.5 * bw, opt_vals, bw, color="#1a73e8", alpha=0.92, label="Pareto 최적")
    ax.set_xticks(mx)
    ax.set_xticklabels([MOOD_KO[m] for m in MOODS], fontsize=9.0)
    ax.set_ylabel("무드별 블라인드 Test 정확도 (%)", fontsize=10.0)
    ax.set_title("B. 세대별 취약 무드(스트리트·그런지·클래식) 정분류율 변화", fontsize=11.0, fontweight="bold")
    ax.set_ylim(50.0, 90.0)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    _style_opt_axis(ax)

    fig.suptitle("Track 4-B 실험 3: 세대 진화 및 경계 타겟 변이(Gen 2) 효과 검증", fontsize=12.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_anchor_plot(sens: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))

    # Panel A: Explicit mood anchor vs No mood anchor by mood
    ax = axes[0]
    by_mood = sens["anchor_summary"]["by_mood"]
    mx = np.arange(len(MOODS))
    w = 0.35
    exp_v = [by_mood[m]["explicit_mean"] * 1000 for m in MOODS]
    non_v = [by_mood[m]["none_mean"] * 1000 for m in MOODS]
    ax.bar(mx - w / 2, exp_v, w, color="#1a73e8", alpha=0.88, label="무드 스타일명 명시 (explicit)")
    ax.bar(mx + w / 2, non_v, w, color="#9aa0a6", alpha=0.82, label="순수 시각 속성만 (none)")
    ax.axhline(0.0, color="#202124", linewidth=0.9)
    for i in range(len(MOODS)):
        delta = exp_v[i] - non_v[i]
        ax.text(i, max(exp_v[i], non_v[i]) + 1.2, f"Δ{delta:+.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(mx)
    ax.set_xticklabels([MOOD_KO[m] for m in MOODS], fontsize=8.8)
    ax.set_ylabel("시각 정렬 마진 ($\\times 10^{-3}$)", fontsize=10.0)
    ax.set_title("A. 명시적 무드 라벨(Style Anchor) 추가 효과", fontsize=11.0, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92)
    _style_opt_axis(ax)

    # Panel B: Template comparison
    ax = axes[1]
    tpl = sens["template_summary"]
    anc = sens["anchor_summary"]
    cats = ["명사구 나열형\n(noun_phrase)", "착장 서술형\n(outfit_wear)", "무드명 미포함\n(anchor=none)", "무드명 포함\n(anchor=explicit)"]
    cvals = [tpl["noun_phrase_mean"] * 1000, tpl["outfit_wear_mean"] * 1000, anc["none_mean"] * 1000, anc["explicit_mean"] * 1000]
    cols = ["#0d652d", "#34a853", "#9aa0a6", "#1a73e8"]
    cx = np.arange(len(cats))
    ax.bar(cx, cvals, color=cols, alpha=0.86, width=0.52)
    for i, v in enumerate(cvals):
        ax.text(i, v + 0.6, f"{v:+.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=9.0)
    ax.set_ylabel("전체 540문장 평균 시각 마진 ($\\times 10^{-3}$)", fontsize=10.0)
    ax.set_title("B. 구문 템플릿 및 무드 앵커 조건별 평균 정렬 마진", fontsize=11.0, fontweight="bold")
    _style_opt_axis(ax)

    fig.suptitle("Track 4-B 어휘·구문 구조 효과: 스타일명 명시 vs 순수 시각 서술", fontsize=12.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

