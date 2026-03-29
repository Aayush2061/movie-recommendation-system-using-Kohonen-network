from pathlib import Path

import streamlit as st

import recommender as core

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

top_k  = 10
radius = 1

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
recs = core.recommend(model, selected, top_k=int(top_k), radius=int(radius))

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