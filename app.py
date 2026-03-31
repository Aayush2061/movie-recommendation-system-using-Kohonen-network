from pathlib import Path

import streamlit as st

import recommender as core
import evaluation as ev

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def _load_model_cached():
    return core.load_or_train()


st.set_page_config(page_title="Movie Recommender (SOM)", layout="wide")
st.title("Movie Recommendation — Kohonen SOM")

try:
    with st.spinner("Loading model (trains on first run — this may take a few minutes)…"):
        model = _load_model_cached()
except Exception as exc:
    st.error(f"Failed to load model: {exc}")
    st.info("Check that `KAGGLE_USERNAME` and `KAGGLE_KEY` are set in `.env`, then refresh.")
    st.stop()

titles = model.get("titles", [])
display_titles = model.get("title_year") or titles

if not titles:
    st.error("Model contains no titles. Delete the saved model and re-train.")
    st.stop()

# ── Tab layout ─────────────────────────────────────────────────────────────────
tab_rec, tab_eval = st.tabs(["🎬 Recommendations", "📊 Evaluation & Charts"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Recommendations (original logic, unchanged)
# ══════════════════════════════════════════════════════════════════════════════
with tab_rec:
    st.subheader("Pick a movie")
    query = st.text_input("Search", placeholder="e.g. Dark Knight")
    query_norm = query.strip().lower()

    matches = (
        [t for t in display_titles if query_norm in t.lower()]
        if query_norm else display_titles[:200]
    )

    if not matches:
        st.warning("No titles match that search.")
        st.stop()

    selected = st.selectbox("Select a movie", matches)

    st.subheader("Recommendations")
    recs = core.recommend(model, selected, top_k=10, radius=1)

    if not recs:
        st.info("No recommendations found. Try increasing the neighbour radius.")
    else:
        st.dataframe(
            [
                {"#": i, "Movie": r["title"], "Score": round(r["score"], 3)}
                for i, r in enumerate(recs, start=1)
            ],
            use_container_width=True,
            hide_index=True,
        )

        # ── Per-query breakdown chart ─────────────────────────────────────────
        st.subheader("Recommendation Breakdown")
        with st.spinner("Generating breakdown chart…"):
            fig_breakdown = ev.plot_recommendation_breakdown(model, selected, recs)
        st.pyplot(fig_breakdown)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Evaluation & Charts
# ══════════════════════════════════════════════════════════════════════════════
with tab_eval:
    st.header("SOM Evaluation Dashboard")
    st.write(
        "All charts below are computed from the trained Kohonen SOM and the loaded "
        "movie dataset. Charts that require running many recommendations may take "
        "a minute to generate — they are cached after the first render."
    )

    # ── Section 1: SOM Structure ──────────────────────────────────────────────
    st.subheader("1 · SOM Structure")

    col1, col2 = st.columns(2)
    with col1:
        with st.spinner("Rendering U-Matrix…"):
            st.pyplot(ev.plot_umatrix(model))
        st.caption(
            "**U-Matrix**: Light cells = cluster boundaries (neurons far apart). "
            "Dark regions = dense clusters of similar movies."
        )

    with col2:
        with st.spinner("Rendering Hit Map…"):
            st.pyplot(ev.plot_hit_map(model))
        st.caption(
            "**Hit Map**: How many movies are assigned to each SOM node. "
            "Overloaded nodes (bright) may benefit from a larger grid."
        )

    # ── Section 2: Quality Metrics ────────────────────────────────────────────
    st.subheader("2 · SOM Quality Metrics")

    col3, col4 = st.columns(2)
    with col3:
        with st.spinner("Computing SOM quality metrics…"):
            st.pyplot(ev.plot_som_quality_metrics(model))
        st.caption(
            "**Quantisation Error**: Average distance of each movie to its BMU weight. "
            "**Topographic Error**: Fraction of movies whose 2 nearest neurons are "
            "non-adjacent on the grid. Both should be as low as possible."
        )

    with col4:
        with st.spinner("Computing silhouette scores by genre…"):
            st.pyplot(ev.plot_silhouette_by_genre(model))
        st.caption(
            "**Silhouette Score**: Measures how tightly each genre clusters on the SOM "
            "relative to other genres. Positive = well-separated, negative = overlap."
        )

    # ── Section 3: Genre Analysis ─────────────────────────────────────────────
    st.subheader("3 · Genre Analysis")

    with st.spinner("Rendering genre heatmaps…"):
        st.pyplot(ev.plot_genre_heatmaps(model))
    st.caption(
        "Each panel shows the density of movies of that genre across the SOM grid. "
        "Warm colours = high concentration."
    )

    with st.spinner("Rendering genre co-occurrence matrix…"):
        st.pyplot(ev.plot_genre_confusion_matrix(model))
    st.caption(
        "**Genre Co-occurrence Matrix**: Each cell counts SOM nodes where both genres "
        "co-exist. Bright cells reveal genre affinities captured by the SOM."
    )

    # ── Section 4: Coverage ───────────────────────────────────────────────────
    st.subheader("4 · Coverage")

    with st.spinner("Rendering coverage chart…"):
        st.pyplot(ev.plot_coverage_and_genre_quality(model))
    st.caption(
        "Left: fraction of SOM nodes that have at least one movie assigned. "
        "Right: per-genre percentage of movies captured in used nodes."
    )

    # ── Section 5: Recommendation Quality ────────────────────────────────────
    st.subheader("5 · Recommendation Quality")

    st.info(
        "⚙️ The charts below run many recommendation queries. "
        "Generation may take 30–90 seconds on the first load."
    )

    col5, col6 = st.columns(2)
    with col5:
        with st.spinner("Computing Precision@K / Recall@K…"):
            st.pyplot(ev.plot_precision_recall_at_k(model, sample_n=80))
        st.caption(
            "**Precision@K**: Fraction of top-K recommendations sharing ≥1 genre with "
            "the query. **Recall@K**: Fraction of all genre-relevant movies retrieved."
        )

    with col6:
        with st.spinner("Computing diversity vs K…"):
            st.pyplot(ev.plot_diversity_vs_k(model, sample_n=60))
        st.caption(
            "**Diversity vs K**: Mean pairwise distance (in feature space) among the "
            "top-K results. Higher = more varied recommendations."
        )

    with st.spinner("Computing recommendation score distribution…"):
        st.pyplot(ev.plot_score_distribution(model, sample_n=80))
    st.caption(
        "Distribution of similarity scores across all sampled recommendation queries. "
        "A right-skewed distribution means most recommendations are highly relevant."
    )

    # ── Section 6: Grid Size Comparison ──────────────────────────────────────
    st.subheader("6 · Grid Size Comparison")
    st.write(
        "Trains a fresh SOM for each grid configuration and measures Quantisation Error, "
        "Topographic Error, Node Coverage, and Precision@10. A weighted Composite Score "
        "is used to rank the configurations and identify the best grid size."
    )
    st.info(
        "⚙️ This section trains multiple SOMs from scratch. "
        "It may take several minutes on the first load."
    )

    with st.spinner("Training and evaluating grid configurations — please wait…"):
        grid_df, best_grid_str, fig_grid = ev.evaluate_grid_configurations(
            model,
            grid_configs=[(10, 10), (15, 15), (20, 20), (25, 25), (30, 30),
                          (20, 30), (30, 20)],
            iterations=2000,
            sample_n=300,
            precision_sample=40,
        )

    st.dataframe(grid_df, use_container_width=True)
    st.caption(
        "**↓** = lower is better · **↑** = higher is better · "
        "Composite Score = 30% QE + 20% TE + 20% Coverage + 30% Precision@10"
    )

    st.pyplot(fig_grid)

    st.success(f"🏆 Best performing grid: {best_grid_str}")