"""
recommender.py — Movie recommendation system using a from-scratch Kohonen SOM.
Depends on kohonen.py in the same directory.
"""

import ast
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import MinMaxScaler, MultiLabelBinarizer

from kohonen import KohonenSOM

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT / ".artifacts"
DATA_DIR = ROOT / "data"
MODEL_PATH = ARTIFACT_DIR / "movies_som_model.joblib"

DEFAULT_KAGGLE_DATASET = "rounakbanik/the-movies-dataset"


# ──────────────────────────────────────────────────────────────────────
# Kaggle credential setup
# ──────────────────────────────────────────────────────────────────────

def setup_kaggle_credentials() -> None:
    load_dotenv(dotenv_path=ROOT / ".env", override=False)
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY") or os.getenv("apikey")
    if not username or not key:
        raise ValueError("Add KAGGLE_USERNAME and KAGGLE_KEY to .env")
    os.environ.setdefault("KAGGLE_USERNAME", username)
    os.environ.setdefault("KAGGLE_KEY", key)
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        kaggle_json.parent.mkdir(parents=True, exist_ok=True)
        kaggle_json.write_text(json.dumps({"username": username, "key": key}, indent=2))
    try:
        os.chmod(kaggle_json, 0o600)
    except PermissionError:
        pass


def ensure_movies_csv() -> Path:
    csv_path = DATA_DIR / "movies50k" / "movies_metadata.csv"
    if csv_path.exists():
        return csv_path
    setup_kaggle_credentials()
    from kaggle.api.kaggle_api_extended import KaggleApi
    slug = os.getenv("KAGGLE_MOVIE_DATASET") or DEFAULT_KAGGLE_DATASET
    out_dir = DATA_DIR / "movies50k"
    out_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset=slug, path=str(out_dir), unzip=True, quiet=False)
    found = list(out_dir.rglob("movies_metadata.csv"))
    if found:
        return found[0]
    raise FileNotFoundError("movies_metadata.csv not found after download.")


# ──────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────

def _parse_genres(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        items = ast.literal_eval(text)
        return [g["name"].strip() for g in items if isinstance(g, dict) and g.get("name")]
    except Exception:
        return []


def load_movies() -> pd.DataFrame:
    df = pd.read_csv(ensure_movies_csv(), low_memory=False)
    for col in ("overview", "genres", "release_date", "tagline",
                "vote_average", "popularity", "runtime", "vote_count"):
        if col not in df.columns:
            df[col] = np.nan if col != "genres" else ""
    df["overview"] = df["overview"].fillna("").astype(str)
    df["tagline"] = df["tagline"].fillna("").astype(str)
    df["genres_list"] = df["genres"].apply(_parse_genres)
    df["year"] = df["release_date"].apply(
        lambda x: float(x[:4]) if isinstance(x, str) and len(x) >= 4 and x[:4].isdigit() else np.nan
    )
    df["title"] = df["title"].astype(str).replace({"nan": None, "": None})
    return df.dropna(subset=["title"]).reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────
# Feature engineering
# ──────────────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame, *, text_max_features: int = 20000,
                   text_svd_components: int = 100):
    mlb = MultiLabelBinarizer()
    genre_ohe = mlb.fit_transform(df["genres_list"].tolist())

    numeric_cols = ["vote_average", "popularity", "runtime", "vote_count", "year"]
    numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float32)
    scaler = MinMaxScaler()
    numeric_scaled = scaler.fit_transform(numeric)

    text_corpus = (
        df["overview"] + " " + df["tagline"] + " " +
        df["genres_list"].apply(lambda g: " ".join(g))
    ).astype(str)

    vectorizer = TfidfVectorizer(max_features=text_max_features, stop_words="english",
                                 ngram_range=(1, 2), min_df=2)
    X_tfidf = vectorizer.fit_transform(text_corpus.tolist())

    n_components = min(text_svd_components, X_tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    text_scaler = MinMaxScaler()
    X_text = text_scaler.fit_transform(svd.fit_transform(X_tfidf).astype(np.float32))

    X = np.hstack([genre_ohe.astype(np.float32), numeric_scaled.astype(np.float32), X_text])
    return mlb, scaler, vectorizer, svd, text_scaler, X


# ──────────────────────────────────────────────────────────────────────
# Train / load
# ──────────────────────────────────────────────────────────────────────

def train_and_save(*, grid_x: int = 30, grid_y: int = 30,
                   sigma_start: float | None = None, sigma_end: float = 0.1,
                   lr_start: float = 0.5, lr_end: float = 0.01,
                   iterations: int = 8000) -> dict:

    # Only requires Kaggle credentials if the dataset needs to be downloaded.
    df = load_movies()
    print(f"Loaded {len(df):,} movies")

    titles = df["title"].astype(str).fillna("").tolist()
    years = df["year"].fillna(0).astype(int).tolist()
    title_year = [f"{t} ({y})" if y else t for t, y in zip(titles, years)]

    mlb, scaler, vectorizer, svd, text_scaler, vectors = build_features(df)

    # ── Train our Kohonen SOM ──────────────────────────────────────────
    som = KohonenSOM(
        grid_x=grid_x,
        grid_y=grid_y,
        input_len=vectors.shape[1],
        sigma_start=sigma_start,
        sigma_end=sigma_end,
        lr_start=lr_start,
        lr_end=lr_end,
        random_seed=42,
    )
    som.train(vectors, iterations=iterations)

    node_to_indices: dict[tuple[int, int], list[int]] = {}
    for idx, vec in enumerate(vectors):
        node_to_indices.setdefault(som.winner(vec), []).append(idx)

    model = {
        "created_at": time.time(),
        "genre_binarizer": mlb,
        "scaler": scaler,
        "text_vectorizer": vectorizer,
        "text_svd": svd,
        "text_scaler": text_scaler,
        "som": som,
        "vectors": vectors,
        "titles": titles,
        "years": years,
        "title_year": title_year,
        "genres_list": df["genres_list"].tolist(),
        "numeric": df[["vote_average", "popularity", "runtime", "vote_count", "year"]]
            .fillna(0.0).to_dict(orient="list"),
        "node_to_indices": node_to_indices,
        "params": {
            "grid_x": grid_x, "grid_y": grid_y,
            "lr_start": lr_start, "lr_end": lr_end,
            "iterations": iterations,
        },
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model


def load_or_train(**kwargs) -> dict:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_and_save(**kwargs)


# ──────────────────────────────────────────────────────────────────────
# Recommendation
# ──────────────────────────────────────────────────────────────────────

def _resolve_title_index(model: dict, title: str) -> int:
    titles = model["titles"]
    years = model["years"]
    title_year = model.get("title_year", [])
    vote_counts = np.array(model["numeric"].get("vote_count", []), dtype=np.float32)

    if title in title_year:
        return title_year.index(title)

    if title.endswith(")") and "(" in title:
        left = title.rfind("(")
        year_str = title[left + 1:-1]
        if year_str.isdigit():
            base = title[:left].strip()
            for i, (t, y) in enumerate(zip(titles, years)):
                if t == base and y == int(year_str):
                    return i

    indices = [i for i, t in enumerate(titles) if t.lower() == title.lower()]
    if not indices:
        raise ValueError(f"Title not found: {title!r}")
    if len(indices) > 1 and vote_counts.size == len(titles):
        return max(indices, key=lambda i: float(vote_counts[i]))
    return indices[0]


def recommend(model: dict, query_title: str, *, top_k: int = 10, radius: int = 1,
              max_candidates: int = 8000, min_votes: int = 500,
              min_rating: float = 5.0) -> list[dict]:

    som: KohonenSOM = model["som"]
    vectors: np.ndarray = model["vectors"]
    titles: list[str] = model["titles"]
    node_to_indices: dict = model["node_to_indices"]
    grid_x = model["params"]["grid_x"]
    grid_y = model["params"]["grid_y"]
    vote_counts = np.array(model["numeric"].get("vote_count", []), dtype=np.float32)
    vote_avgs = np.array(model["numeric"].get("vote_average", []), dtype=np.float32)

    qidx = _resolve_title_index(model, query_title)
    qvec = vectors[qidx]
    bmu = som.winner(qvec)

    candidate_set: set[int] = set()
    for r in range(max(0, radius), min(6, radius + 4)):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                x, y = bmu[0] + dx, bmu[1] + dy
                if 0 <= x < grid_x and 0 <= y < grid_y:
                    candidate_set.update(node_to_indices.get((x, y), []))
        if len(candidate_set) >= min(max_candidates, top_k * 200):
            break

    candidates = list(candidate_set)[:max_candidates]

    if vote_counts.size == len(titles):
        filtered = [
            i for i in candidates
            if i != qidx
            and vote_counts[i] >= min_votes
            and vote_avgs[i] >= min_rating
        ]
        if len(filtered) >= top_k:
            candidates = filtered

    dists = euclidean_distances([qvec], vectors[candidates])[0]
    results = []
    for rank in np.argsort(dists):
        i = candidates[int(rank)]
        if i == qidx:
            continue
        results.append({
            "title": titles[i],
            "score": float(1.0 / (1.0 + dists[int(rank)])),
            "distance": float(dists[int(rank)]),
        })
        if len(results) >= top_k:
            break
    return results


# ──────────────────────────────────────────────────────────────────────
# CLI demo
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = load_or_train(iterations=4000)
    query = "The Dark Knight (2008)"
    print(f"\nBecause you watched: {query}\n")
    for r in recommend(model, query, top_k=5):
        print(f"  ({r['score']:.3f})  {r['title']}")