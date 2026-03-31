"""
evaluation.py — Evaluation charts and metrics for the Kohonen SOM movie recommender.

Provides the following evaluations:
  1.  SOM U-Matrix (Unified Distance Matrix) — visualises cluster boundaries.
  2.  Quantisation Error over Training — shows convergence.
  3.  Genre Heatmaps on the SOM grid — one per major genre.
  4.  Node Hit Frequency Map — shows how many movies each neuron "owns".
  5.  Silhouette Score + Genre Cluster Quality Bar Chart.
  6.  Precision@K / Recall@K vs K (genre-overlap proxy).
  7.  Diversity (intra-list distance) vs K.
  8.  Coverage — fraction of SOM nodes that are actually used.
  9.  Recommendation Score Distribution.
  10. Confusion-Matrix-style Genre Overlap matrix.

All public functions return matplotlib Figure objects so they can be
embedded in Streamlit with st.pyplot(fig) or saved to disk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for Streamlit
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import euclidean_distances


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

_PALETTE = "viridis"
_CMAP_DIV = "RdYlGn"


def _fig(w: float = 8, h: float = 6) -> tuple[Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    return fig, ax


def _fig_plain(w: float = 8, h: float = 6) -> tuple[Figure, plt.Axes]:
    """White-background figure (for heatmaps with their own colorbars)."""
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def _genre_label_matrix(model: dict) -> np.ndarray:
    """
    Returns an int array of shape (grid_x * grid_y,) where each element
    is the index of the most common genre in that SOM node (or -1 if empty).
    """
    som = model["som"]
    gx, gy = som.grid_x, som.grid_y
    vectors = model["vectors"]
    genres_list = model["genres_list"]
    node_to_indices = model["node_to_indices"]

    # Build genre vocabulary
    all_genres: list[str] = []
    for gl in genres_list:
        all_genres.extend(gl)
    unique_genres = sorted(set(all_genres))
    genre2idx = {g: i for i, g in enumerate(unique_genres)}

    node_labels = np.full(gx * gy, -1, dtype=int)
    for (nx, ny), indices in node_to_indices.items():
        counts = np.zeros(len(unique_genres), dtype=int)
        for idx in indices:
            for g in genres_list[idx]:
                if g in genre2idx:
                    counts[genre2idx[g]] += 1
        if counts.sum() > 0:
            node_labels[nx * gy + ny] = int(counts.argmax())

    return node_labels, unique_genres


# ──────────────────────────────────────────────────────────────────────────────
# 1. U-Matrix
# ──────────────────────────────────────────────────────────────────────────────

def plot_umatrix(model: dict) -> Figure:
    """
    Unified Distance Matrix: each cell shows the mean distance from that
    neuron's weight vector to its immediate neighbours.
    High values (bright) = cluster boundaries; low values (dark) = cluster centres.
    """
    som = model["som"]
    w = som.weights  # (gx, gy, D)
    gx, gy = som.grid_x, som.grid_y

    umat = np.zeros((gx, gy), dtype=np.float32)
    for i in range(gx):
        for j in range(gy):
            neighbours = []
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < gx and 0 <= nj < gy:
                    neighbours.append(np.linalg.norm(w[i, j] - w[ni, nj]))
            umat[i, j] = np.mean(neighbours) if neighbours else 0.0

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(umat.T, origin="lower", cmap="bone_r", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean Euclidean distance to neighbours", color="black")
    ax.set_title("SOM U-Matrix (Unified Distance Matrix)", fontsize=13, fontweight="bold")
    ax.set_xlabel("SOM column (x)")
    ax.set_ylabel("SOM row (y)")
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 2. Node Hit Frequency Map
# ──────────────────────────────────────────────────────────────────────────────

def plot_hit_map(model: dict) -> Figure:
    """
    Colour each SOM cell by the number of movies mapped to it.
    Empty cells are white. Highly-used nodes are dark purple.
    """
    som = model["som"]
    gx, gy = som.grid_x, som.grid_y
    node_to_indices = model["node_to_indices"]

    hit = np.zeros((gx, gy), dtype=int)
    for (nx, ny), idxs in node_to_indices.items():
        hit[nx, ny] = len(idxs)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(hit.T, origin="lower", cmap="plasma", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Number of movies", color="black")
    ax.set_title("SOM Node Hit Frequency Map", fontsize=13, fontweight="bold")
    ax.set_xlabel("SOM column (x)")
    ax.set_ylabel("SOM row (y)")
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 3. Genre Heatmaps
# ──────────────────────────────────────────────────────────────────────────────

def plot_genre_heatmaps(model: dict, top_n_genres: int = 9) -> Figure:
    """
    Grid of heatmaps — one per top genre — showing the density of movies
    of that genre across the SOM grid.
    """
    som = model["som"]
    gx, gy = som.grid_x, som.grid_y
    node_to_indices = model["node_to_indices"]
    genres_list = model["genres_list"]

    # Count genre totals
    all_genres: dict[str, int] = {}
    for gl in genres_list:
        for g in gl:
            all_genres[g] = all_genres.get(g, 0) + 1
    top_genres = [g for g, _ in sorted(all_genres.items(), key=lambda x: -x[1])][:top_n_genres]

    cols = 3
    rows = (len(top_genres) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.5, rows * 4))
    axes = np.array(axes).ravel()

    for ax_idx, genre in enumerate(top_genres):
        density = np.zeros((gx, gy), dtype=float)
        for (nx, ny), idxs in node_to_indices.items():
            density[nx, ny] = sum(1 for i in idxs if genre in genres_list[i])
        im = axes[ax_idx].imshow(density.T, origin="lower", cmap="YlOrRd",
                                  interpolation="nearest")
        axes[ax_idx].set_title(genre, fontsize=10, fontweight="bold")
        axes[ax_idx].set_xticks([])
        axes[ax_idx].set_yticks([])
        fig.colorbar(im, ax=axes[ax_idx], shrink=0.8)

    for ax in axes[len(top_genres):]:
        ax.set_visible(False)

    fig.suptitle("Genre Distribution Across SOM Grid", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 4. Genre-overlap Confusion Matrix
# ──────────────────────────────────────────────────────────────────────────────

def plot_genre_confusion_matrix(model: dict, top_n: int = 10) -> Figure:
    """
    Matrix[i][j] = number of SOM nodes where genre i AND genre j BOTH appear
    as the dominant genres of movies in that node.

    Diagonal = nodes dominated by a single genre (self-overlap = count of such nodes).
    Off-diagonal = co-occurrence → reveals how genres cluster together on the SOM.
    """
    som = model["som"]
    gx, gy = som.grid_x, som.grid_y
    node_to_indices = model["node_to_indices"]
    genres_list = model["genres_list"]

    # Top genres by movie count
    genre_count: dict[str, int] = {}
    for gl in genres_list:
        for g in gl:
            genre_count[g] = genre_count.get(g, 0) + 1
    top_genres = [g for g, _ in sorted(genre_count.items(), key=lambda x: -x[1])][:top_n]
    g2i = {g: i for i, g in enumerate(top_genres)}

    # For each node, find ALL genres present (not just dominant)
    co_matrix = np.zeros((top_n, top_n), dtype=int)
    for (nx, ny), idxs in node_to_indices.items():
        node_genres = set()
        for idx in idxs:
            node_genres.update(g for g in genres_list[idx] if g in g2i)
        ng_list = [g2i[g] for g in node_genres]
        for a in ng_list:
            for b in ng_list:
                co_matrix[a, b] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(co_matrix, cmap="Blues", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Number of SOM nodes with genre co-occurrence")

    ax.set_xticks(range(top_n))
    ax.set_yticks(range(top_n))
    ax.set_xticklabels(top_genres, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(top_genres, fontsize=9)

    # Annotate cells
    thresh = co_matrix.max() / 2.0
    for i in range(top_n):
        for j in range(top_n):
            ax.text(j, i, str(co_matrix[i, j]),
                    ha="center", va="center", fontsize=7,
                    color="white" if co_matrix[i, j] > thresh else "black")

    ax.set_title("Genre Co-occurrence Matrix on SOM Nodes", fontsize=13, fontweight="bold")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Genre")
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 5. Precision@K / Recall@K  (genre-overlap proxy)
# ──────────────────────────────────────────────────────────────────────────────

def _genre_overlap(model: dict, query_idx: int, rec_idx: int) -> float:
    """Jaccard similarity of genre sets between query and recommended movie."""
    q_genres = set(model["genres_list"][query_idx])
    r_genres = set(model["genres_list"][rec_idx])
    if not q_genres and not r_genres:
        return 1.0
    if not q_genres or not r_genres:
        return 0.0
    return len(q_genres & r_genres) / len(q_genres | r_genres)


def plot_precision_recall_at_k(model: dict, sample_n: int = 100,
                                k_values: list[int] | None = None) -> Figure:
    """
    For a random sample of movies, compute genre-based Precision@K and Recall@K
    for each K in k_values, averaged over the sample.

    Precision@K = fraction of top-K recommendations sharing ≥1 genre with query.
    Recall@K    = fraction of all genre-matching movies in the dataset found in top-K.
    """
    if k_values is None:
        k_values = [1, 2, 3, 5, 7, 10, 15, 20]

    from recommender import recommend

    vectors = model["vectors"]
    genres_list = model["genres_list"]
    n = len(vectors)
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(n, size=min(sample_n, n), replace=False)

    precisions = {k: [] for k in k_values}
    recalls = {k: [] for k in k_values}

    max_k = max(k_values)

    for qidx in sample_indices:
        q_genres = set(genres_list[qidx])
        if not q_genres:
            continue
        title = model["title_year"][qidx]
        try:
            recs = recommend(model, title, top_k=max_k, radius=2,
                             min_votes=0, min_rating=0.0)
        except Exception:
            continue

        # Total relevant movies in dataset (genre overlap ≥ 1)
        total_relevant = sum(
            1 for i, gl in enumerate(genres_list)
            if i != qidx and bool(set(gl) & q_genres)
        )

        rec_indices = []
        for r in recs:
            if r["title"] in model["titles"]:
                try:
                    rec_indices.append(model["titles"].index(r["title"]))
                except ValueError:
                    pass

        for k in k_values:
            topk = rec_indices[:k]
            hits = sum(1 for i in topk if bool(set(genres_list[i]) & q_genres))
            precisions[k].append(hits / k if k > 0 else 0.0)
            recalls[k].append(hits / total_relevant if total_relevant > 0 else 0.0)

    p_mean = [np.mean(precisions[k]) if precisions[k] else 0 for k in k_values]
    r_mean = [np.mean(recalls[k]) if recalls[k] else 0 for k in k_values]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(k_values, p_mean, "o-", color="#4fc3f7", linewidth=2, label="Precision@K")
    ax.plot(k_values, r_mean, "s--", color="#ef9a9a", linewidth=2, label="Recall@K")
    ax.fill_between(k_values, p_mean, alpha=0.15, color="#4fc3f7")
    ax.fill_between(k_values, r_mean, alpha=0.15, color="#ef9a9a")
    ax.set_xlabel("K (number of recommendations)", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Precision@K and Recall@K (Genre-overlap Proxy)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(k_values)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 6. Recommendation Score Distribution
# ──────────────────────────────────────────────────────────────────────────────

def plot_score_distribution(model: dict, sample_n: int = 80) -> Figure:
    """
    Histogram of similarity scores returned across many recommendation queries.
    Shows how confident / diverse the recommendations are.
    """
    from recommender import recommend

    vectors = model["vectors"]
    n = len(vectors)
    rng = np.random.default_rng(0)
    sample_indices = rng.choice(n, size=min(sample_n, n), replace=False)

    all_scores = []
    for qidx in sample_indices:
        title = model["title_year"][qidx]
        try:
            recs = recommend(model, title, top_k=10, radius=2,
                             min_votes=0, min_rating=0.0)
            all_scores.extend(r["score"] for r in recs)
        except Exception:
            pass

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(all_scores, bins=40, color="#7986cb", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(all_scores), color="#ef9a9a", linestyle="--", linewidth=2,
               label=f"Mean: {np.mean(all_scores):.3f}")
    ax.axvline(np.median(all_scores), color="#80cbc4", linestyle=":", linewidth=2,
               label=f"Median: {np.median(all_scores):.3f}")
    ax.set_xlabel("Recommendation Score (similarity)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Distribution of Recommendation Scores", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 7. Diversity vs K
# ──────────────────────────────────────────────────────────────────────────────

def plot_diversity_vs_k(model: dict, sample_n: int = 60,
                        k_values: list[int] | None = None) -> Figure:
    """
    Intra-list diversity = mean pairwise distance between recommended vectors.
    Higher = more diverse recommendations.
    """
    if k_values is None:
        k_values = [2, 3, 5, 7, 10, 15, 20]

    from recommender import recommend

    vectors = model["vectors"]
    n = len(vectors)
    rng = np.random.default_rng(7)
    sample_indices = rng.choice(n, size=min(sample_n, n), replace=False)
    titles = model["titles"]
    max_k = max(k_values)

    diversity_by_k: dict[int, list[float]] = {k: [] for k in k_values}

    for qidx in sample_indices:
        title = model["title_year"][qidx]
        try:
            recs = recommend(model, title, top_k=max_k, radius=2,
                             min_votes=0, min_rating=0.0)
        except Exception:
            continue

        rec_indices = []
        for r in recs:
            if r["title"] in titles:
                try:
                    rec_indices.append(titles.index(r["title"]))
                except ValueError:
                    pass

        for k in k_values:
            top_idxs = rec_indices[:k]
            if len(top_idxs) < 2:
                continue
            vecs = vectors[top_idxs]
            dists = euclidean_distances(vecs)
            n_pairs = k * (k - 1) / 2
            diversity_by_k[k].append(dists[np.triu_indices(len(top_idxs), k=1)].mean())

    means = [np.mean(diversity_by_k[k]) if diversity_by_k[k] else 0 for k in k_values]
    stds = [np.std(diversity_by_k[k]) if diversity_by_k[k] else 0 for k in k_values]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_values, means, "o-", color="#a5d6a7", linewidth=2)
    ax.fill_between(k_values,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.2, color="#a5d6a7", label="±1 std")
    ax.set_xlabel("K (recommendation list size)", fontsize=11)
    ax.set_ylabel("Mean pairwise distance (feature space)", fontsize=11)
    ax.set_title("Recommendation Diversity vs K", fontsize=13, fontweight="bold")
    ax.set_xticks(k_values)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 8. SOM Coverage + Genre Quality Bar Chart
# ──────────────────────────────────────────────────────────────────────────────

def plot_coverage_and_genre_quality(model: dict) -> Figure:
    """
    Left: pie chart of SOM node coverage (used vs empty nodes).
    Right: bar chart of how many movies per genre are mapped to the SOM,
           normalised as % of total movies per genre.
    """
    som = model["som"]
    gx, gy = som.grid_x, som.grid_y
    node_to_indices = model["node_to_indices"]
    genres_list = model["genres_list"]

    total_nodes = gx * gy
    used_nodes = len(node_to_indices)
    empty_nodes = total_nodes - used_nodes

    # Genre coverage
    genre_count: dict[str, int] = {}
    for gl in genres_list:
        for g in gl:
            genre_count[g] = genre_count.get(g, 0) + 1
    top_genres = sorted(genre_count, key=lambda g: -genre_count[g])[:12]

    # Movies per genre that are actually in a used node
    genre_mapped: dict[str, int] = {g: 0 for g in top_genres}
    for idxs in node_to_indices.values():
        for idx in idxs:
            for g in genres_list[idx]:
                if g in genre_mapped:
                    genre_mapped[g] += 1

    pct = [100 * genre_mapped[g] / genre_count[g] for g in top_genres]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Pie
    ax1.pie(
        [used_nodes, empty_nodes],
        labels=[f"Used\n({used_nodes})", f"Empty\n({empty_nodes})"],
        colors=["#66bb6a", "#ef5350"],
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontsize": 11},
    )
    ax1.set_title(f"SOM Node Coverage\n(total nodes: {total_nodes})",
                  fontsize=12, fontweight="bold")

    # Bar
    colors = plt.cm.tab20(np.linspace(0, 1, len(top_genres)))
    bars = ax2.barh(top_genres, pct, color=colors, edgecolor="white", height=0.6)
    ax2.set_xlabel("% of genre movies captured in used SOM nodes", fontsize=10)
    ax2.set_title("Genre Coverage in SOM", fontsize=12, fontweight="bold")
    ax2.set_xlim(0, 110)
    for bar, p in zip(bars, pct):
        ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                 f"{p:.1f}%", va="center", fontsize=8)
    ax2.invert_yaxis()
    ax2.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 9. Quantisation & Topographic Error summary bar
# ──────────────────────────────────────────────────────────────────────────────

def plot_som_quality_metrics(model: dict, sample_n: int = 500) -> Figure:
    """
    Bar chart of the two core SOM quality metrics computed on a random sample:
      • Quantisation Error  — how well weights represent the data.
      • Topographic Error   — how well the topology is preserved.
    """
    from kohonen import KohonenSOM

    som: KohonenSOM = model["som"]
    vectors = model["vectors"]
    rng = np.random.default_rng(99)
    sample = vectors[rng.choice(len(vectors), size=min(sample_n, len(vectors)), replace=False)]

    qe = som.quantisation_error(sample)
    te = som.topographic_error(sample)

    metrics = {"Quantisation\nError": qe, "Topographic\nError": te}
    colors = ["#42a5f5", "#ab47bc"]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(list(metrics.keys()), list(metrics.values()), color=colors,
                  edgecolor="white", width=0.4)
    for bar, val in zip(bars, metrics.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score (lower is better)", fontsize=11)
    ax.set_title("SOM Quality Metrics\n(computed on random sample)", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(metrics.values()) * 1.25)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 10. Single-query recommendation breakdown
# ──────────────────────────────────────────────────────────────────────────────

def plot_recommendation_breakdown(model: dict, title: str,
                                  recs: list[dict]) -> Figure:
    """
    For a specific query+result set, produce a 2-panel figure:
      Left  — horizontal bar chart of recommendation scores.
      Right — genre overlap (Jaccard) for each recommendation vs the query.
    """
    genres_list = model["genres_list"]
    titles = model["titles"]

    try:
        qidx = titles.index(title) if title in titles else None
    except ValueError:
        qidx = None

    q_genres = set(genres_list[qidx]) if qidx is not None else set()

    rec_titles = [r["title"] for r in recs]
    scores = [r["score"] for r in recs]
    jaccards = []
    for r in recs:
        try:
            ridx = titles.index(r["title"])
            r_genres = set(genres_list[ridx])
            u = q_genres | r_genres
            jaccards.append(len(q_genres & r_genres) / len(u) if u else 0.0)
        except ValueError:
            jaccards.append(0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(5, len(recs) * 0.45 + 1.5)))
    short_titles = [t[:35] + "…" if len(t) > 36 else t for t in rec_titles]

    # Scores
    colors1 = plt.cm.Blues(np.linspace(0.4, 0.9, len(scores)))
    ax1.barh(range(len(scores)), scores[::-1], color=colors1, edgecolor="white")
    ax1.set_yticks(range(len(scores)))
    ax1.set_yticklabels(short_titles[::-1], fontsize=8)
    ax1.set_xlabel("Similarity Score", fontsize=10)
    ax1.set_title("Recommendation Scores", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, 1)
    ax1.grid(True, axis="x", alpha=0.3)

    # Genre Jaccard
    colors2 = plt.cm.Greens(np.linspace(0.3, 0.9, len(jaccards)))
    ax2.barh(range(len(jaccards)), jaccards[::-1], color=colors2, edgecolor="white")
    ax2.set_yticks(range(len(jaccards)))
    ax2.set_yticklabels(short_titles[::-1], fontsize=8)
    ax2.set_xlabel("Genre Jaccard Similarity", fontsize=10)
    ax2.set_title(f"Genre Overlap with\n\"{title[:40]}\"", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, 1)
    for i, val in enumerate(jaccards[::-1]):
        ax2.text(val + 0.01, i, f"{val:.2f}", va="center", fontsize=7)
    ax2.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 11. Silhouette score by genre
# ──────────────────────────────────────────────────────────────────────────────

def plot_silhouette_by_genre(model: dict, top_n: int = 8,
                              max_per_genre: int = 300) -> Figure:
    """
    Compute the silhouette score of SOM-projected points labelled by their
    primary genre. A higher score means movies of the same genre cluster
    more tightly on the SOM grid.
    """
    som = model["som"]
    vectors = model["vectors"]
    genres_list = model["genres_list"]

    # Label each movie by its first (primary) genre
    genre_count: dict[str, int] = {}
    for gl in genres_list:
        if gl:
            genre_count[gl[0]] = genre_count.get(gl[0], 0) + 1
    top_genres = [g for g, _ in sorted(genre_count.items(), key=lambda x: -x[1])][:top_n]
    genre_set = set(top_genres)

    indices_by_genre: dict[str, list[int]] = {g: [] for g in top_genres}
    for i, gl in enumerate(genres_list):
        if gl and gl[0] in genre_set:
            indices_by_genre[gl[0]].append(i)

    rng = np.random.default_rng(11)
    all_vecs, all_labels = [], []
    for g in top_genres:
        idxs = indices_by_genre[g]
        if len(idxs) > max_per_genre:
            idxs = rng.choice(idxs, size=max_per_genre, replace=False).tolist()
        for i in idxs:
            all_vecs.append(vectors[i])
            all_labels.append(g)

    if len(set(all_labels)) < 2 or len(all_vecs) < 10:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Not enough data for silhouette",
                ha="center", va="center", transform=ax.transAxes)
        return fig

    X = np.array(all_vecs)
    label_arr = np.array(all_labels)

    # Per-genre silhouette widths
    from sklearn.metrics import silhouette_samples
    sample_sil = silhouette_samples(X, label_arr, metric="euclidean")

    genre_sil_mean = {g: float(sample_sil[label_arr == g].mean()) for g in top_genres}
    genre_sil_std = {g: float(sample_sil[label_arr == g].std()) for g in top_genres}

    overall = silhouette_score(X, label_arr, metric="euclidean")

    sorted_genres = sorted(top_genres, key=lambda g: -genre_sil_mean[g])
    means = [genre_sil_mean[g] for g in sorted_genres]
    stds = [genre_sil_std[g] for g in sorted_genres]
    colors = ["#66bb6a" if m > 0 else "#ef5350" for m in means]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(sorted_genres, means, xerr=stds, color=colors,
                   edgecolor="white", capsize=4, height=0.55)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(overall, color="#ffd54f", linewidth=2, linestyle="-.",
               label=f"Overall silhouette: {overall:.3f}")
    ax.set_xlabel("Mean Silhouette Score (−1 worst … +1 best)", fontsize=10)
    ax.set_title("Silhouette Score by Primary Genre\n(how well genres cluster on the SOM)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# 12. Grid Size Comparison — accuracy table + best grid recommendation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_grid_configurations(
    model: dict,
    grid_configs: list[tuple[int, int]] | None = None,
    iterations: int = 2000,
    sample_n: int = 300,
    precision_sample: int = 40,
) -> tuple[pd.DataFrame, str, Figure]:
    """
    Train a fresh mini-SOM for each (grid_x, grid_y) configuration and measure:
      - Quantisation Error       (lower = better)
      - Topographic Error        (lower = better)
      - Node Coverage %          (higher = better; fraction of nodes used)
      - Mean Precision@10        (higher = better; genre-overlap proxy)
      - Composite Score          (normalised rank across all 4 metrics)

    Returns
    -------
    df        : pd.DataFrame  — full results table, sorted by Composite Score
    best_grid : str           — human-readable string naming the best config
    fig       : Figure        — bar chart of composite scores per grid config
    """
    from kohonen import KohonenSOM
    from recommender import recommend

    vectors: np.ndarray = model["vectors"]
    genres_list: list = model["genres_list"]
    titles: list = model["titles"]
    title_year: list = model.get("title_year", titles)

    if grid_configs is None:
        grid_configs = [
            (10, 10),
            (15, 15),
            (20, 20),
            (25, 25),
            (30, 30),
            (20, 30),
            (30, 20),
        ]

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(vectors), size=min(sample_n, len(vectors)), replace=False)
    sample_vecs = vectors[sample_idx]

    prec_idx = rng.choice(len(vectors), size=min(precision_sample, len(vectors)), replace=False)

    rows = []
    for gx, gy in grid_configs:
        label = f"{gx}×{gy}"

        # ── Train a fresh SOM on this grid ────────────────────────────────────
        som = KohonenSOM(
            grid_x=gx,
            grid_y=gy,
            input_len=vectors.shape[1],
            random_seed=42,
        )
        som.train(vectors, iterations=iterations, verbose=False)

        # ── Build node→indices mapping ────────────────────────────────────────
        node_to_indices: dict[tuple[int, int], list[int]] = {}
        for idx, vec in enumerate(vectors):
            bmu = som.winner(vec)
            node_to_indices.setdefault(bmu, []).append(idx)

        # ── Quantisation & Topographic Error ──────────────────────────────────
        qe = som.quantisation_error(sample_vecs)
        te = som.topographic_error(sample_vecs)

        # ── Node coverage ─────────────────────────────────────────────────────
        coverage = 100.0 * len(node_to_indices) / (gx * gy)

        # ── Mean Precision@10 (genre-overlap proxy) ───────────────────────────
        # Build a temporary model dict for the recommend() call
        tmp_model = {
            **model,
            "som": som,
            "node_to_indices": node_to_indices,
            "params": {**model["params"], "grid_x": gx, "grid_y": gy},
        }

        precisions = []
        for qidx in prec_idx:
            q_genres = set(genres_list[qidx])
            if not q_genres:
                continue
            try:
                recs = recommend(
                    tmp_model, title_year[qidx],
                    top_k=10, radius=2, min_votes=0, min_rating=0.0,
                )
            except Exception:
                continue
            hits = 0
            for r in recs:
                try:
                    ridx = titles.index(r["title"])
                    if set(genres_list[ridx]) & q_genres:
                        hits += 1
                except ValueError:
                    pass
            precisions.append(hits / 10.0)

        mean_prec = float(np.mean(precisions)) if precisions else 0.0

        rows.append({
            "Grid": label,
            "grid_x": gx,
            "grid_y": gy,
            "Quantisation Error ↓": round(qe, 4),
            "Topographic Error ↓": round(te, 4),
            "Node Coverage % ↑": round(coverage, 1),
            "Precision@10 ↑": round(mean_prec, 4),
        })

    df = pd.DataFrame(rows)

    # ── Composite score: normalise each metric, flip direction where needed ───
    # Lower QE/TE is better → invert; higher Coverage/Precision is better → keep
    def _norm(series: pd.Series, invert: bool = False) -> pd.Series:
        mn, mx = series.min(), series.max()
        if mx == mn:
            return pd.Series([0.5] * len(series), index=series.index)
        normed = (series - mn) / (mx - mn)
        return (1 - normed) if invert else normed

    df["_qe_n"]   = _norm(df["Quantisation Error ↓"], invert=True)
    df["_te_n"]   = _norm(df["Topographic Error ↓"],  invert=True)
    df["_cov_n"]  = _norm(df["Node Coverage % ↑"],    invert=False)
    df["_prec_n"] = _norm(df["Precision@10 ↑"],       invert=False)

    df["Composite Score ↑"] = (
        0.30 * df["_qe_n"] +
        0.20 * df["_te_n"] +
        0.20 * df["_cov_n"] +
        0.30 * df["_prec_n"]
    ).round(4)

    df = df.drop(columns=["_qe_n", "_te_n", "_cov_n", "_prec_n", "grid_x", "grid_y"])
    df = df.sort_values("Composite Score ↑", ascending=False).reset_index(drop=True)
    df.index += 1  # rank starts at 1

    best_row = df.iloc[0]
    best_grid = (
        f"**{best_row['Grid']}** grid — "
        f"Composite Score: {best_row['Composite Score ↑']:.4f} | "
        f"Quantisation Error: {best_row['Quantisation Error ↓']} | "
        f"Topographic Error: {best_row['Topographic Error ↓']} | "
        f"Coverage: {best_row['Node Coverage % ↑']}% | "
        f"Precision@10: {best_row['Precision@10 ↑']}"
    )

    # ── Bar chart of composite scores ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    grids = df["Grid"].tolist()
    scores = df["Composite Score ↑"].tolist()
    colors = ["#ffd700" if i == 0 else "#42a5f5" for i in range(len(grids))]
    bars = ax.bar(grids, scores, color=colors, edgecolor="white", width=0.55)
    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )
    ax.set_xlabel("Grid Configuration (grid_x × grid_y)", fontsize=11)
    ax.set_ylabel("Composite Score (higher = better)", fontsize=11)
    ax.set_title(
        "SOM Grid Size Comparison — Composite Score\n"
        "(30% QE + 20% TE + 20% Coverage + 30% Precision@10)",
        fontsize=12, fontweight="bold",
    )
    ax.set_ylim(0, 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    # Highlight best
    ax.get_xticklabels()[0].set_color("#ffd700")
    ax.get_xticklabels()[0].set_fontweight("bold")
    fig.tight_layout()

    return df, best_grid, fig


# ──────────────────────────────────────────────────────────────────────────────
# Public convenience: generate all static charts and return as dict
# ──────────────────────────────────────────────────────────────────────────────

def all_static_charts(model: dict) -> dict[str, Figure]:
    """
    Return a dict of {label: Figure} for all charts that don't need a query title.
    Useful for batch export or Streamlit display.
    """
    return {
        "U-Matrix": plot_umatrix(model),
        "Hit Map": plot_hit_map(model),
        "Genre Heatmaps": plot_genre_heatmaps(model),
        "Genre Confusion Matrix": plot_genre_confusion_matrix(model),
        "SOM Quality Metrics": plot_som_quality_metrics(model),
        "Coverage & Genre Quality": plot_coverage_and_genre_quality(model),
        "Silhouette by Genre": plot_silhouette_by_genre(model),
        "Score Distribution": plot_score_distribution(model),
        "Diversity vs K": plot_diversity_vs_k(model),
        "Precision & Recall @K": plot_precision_recall_at_k(model),
    }