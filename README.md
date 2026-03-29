# Movie Recommender (Kohonen SOM)

A simple movie recommendation demo built with a **from-scratch Kohonen Self‑Organizing Map (SOM)** and a **Streamlit** UI.

On first run the app trains a SOM on features derived from the movies metadata dataset (text + genres + numeric stats) and caches the trained model under `.artifacts/`.

## Project structure

- `app.py` — Streamlit UI
- `recommender.py` — data loading, feature engineering, train/load, and recommendation logic
- `kohonen.py` — Kohonen SOM implementation (numpy only)
- `data/` — datasets (a copy is included in this repo; see notes below)

## Quickstart

### 1) Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -U pip
pip install streamlit numpy pandas scikit-learn joblib python-dotenv kaggle
```

### 3) (Optional) Kaggle credentials

If `data/movies50k/movies_metadata.csv` is missing, the code will try to download it from Kaggle.

Create a `.env` file in the project root:

```env
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_key
# Optional override
# KAGGLE_MOVIE_DATASET=rounakbanik/the-movies-dataset
```

### 4) Run the app

```bash
streamlit run app.py
```

Notes:
- The first run may take a few minutes because the model trains if it can’t find `.artifacts/movies_som_model.joblib`.
- If you want to force retraining, delete `.artifacts/movies_som_model.joblib` and restart the app.

## CLI demo

You can also run a small console demo:

```bash
python recommender.py
```

## Dataset notes

The default dataset slug is `rounakbanik/the-movies-dataset` (Kaggle). This project primarily uses `movies_metadata.csv`.

Depending on how you plan to publish this repository, you may want to avoid committing large CSV files (or use Git LFS).