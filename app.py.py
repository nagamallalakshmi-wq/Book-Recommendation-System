import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Book Recommendation System", page_icon="📚", layout="wide")

MODEL_PATH = Path(__file__).with_name("book_recommender.pkl")
CATALOG_PATH = Path(__file__).with_name("books_model_catalog.csv")

@st.cache_resource
def load_assets():
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)
    catalog = pd.read_csv(CATALOG_PATH, dtype={"ISBN": str})
    # The notebook's catalog is saved in the same order as isbn_ids.
    user_ids = list(model["user_ids"])
    uid2pos = {int(uid): i for i, uid in enumerate(user_ids)}
    rated_by = model["rated_by"]
    n_items = len(model["isbn_ids"])
    counts = np.zeros(n_items, dtype=int)
    for rated_items in rated_by.values():
        counts += np.bincount(np.asarray(rated_items, dtype=int), minlength=n_items)
    return model, catalog, uid2pos, rated_by, counts

try:
    model, catalog, uid2pos, rated_by, item_counts = load_assets()
except FileNotFoundError:
    st.error("Model files not found. Run the notebook's final artifact-saving cell first, then place book_recommender.pkl and books_model_catalog.csv beside app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load model files: {exc}")
    st.stop()

MIN_CAND = 10
SHRINK = float(model.get("SHRINK", 1.0))
mu = float(model["mu"])
b_i = np.asarray(model["b_i"])
num_i = model["num_i"]
den_i = model["den_i"]
W_item = model["W_item"]

st.title("📚 Book Recommendation System")
st.write("Discover books using collaborative filtering trained on the Book-Crossing dataset.")
st.caption("For known users, recommendations use item-based collaborative filtering. New users receive popular books as a cold-start recommendation.")


def get_recommendations(user_id, n=10):
    if user_id in uid2pos:
        u = uid2pos[user_id]
        residual = num_i[u].toarray().ravel() / (den_i[u].toarray().ravel() + SHRINK)
        scores = mu + b_i + residual
        seen = np.asarray(rated_by.get(u, []), dtype=int)
    else:
        scores = mu + b_i
        seen = np.array([], dtype=int)

    scores = scores.astype(float)
    scores[seen] = -np.inf
    scores[item_counts < MIN_CAND] = -np.inf
    available = np.flatnonzero(np.isfinite(scores))
    if len(available) == 0:
        return pd.DataFrame()
    top = available[np.argsort(scores[available])[::-1][:n]]
    result = catalog.iloc[top].copy()
    result["Predicted rating"] = np.clip(scores[top], 1, 10).round(2)
    result["Number of ratings"] = item_counts[top]
    return result.reset_index(drop=True)


def find_similar_books(title, n=10):
    matches = catalog[ catalog["Title"].fillna("").str.contains(title, case=False, regex=False) ]
    if matches.empty:
        return None, pd.DataFrame()
    seed_index = int(matches.index[0])
    similarities = W_item[seed_index].toarray().ravel()
    similarities[seed_index] = 0
    valid = np.flatnonzero(similarities > 0)
    top = valid[np.argsort(similarities[valid])[::-1][:n]]
    result = catalog.iloc[top].copy()
    result["Similarity"] = similarities[top].round(3)
    return catalog.iloc[seed_index], result.reset_index(drop=True)


tab_user, tab_book = st.tabs(["Recommend by User ID", "Find Similar Books"])

with tab_user:
    st.subheader("Personalized recommendations")
    user_value = st.number_input("Enter User ID", min_value=1, step=1, value=next(iter(uid2pos)) if uid2pos else 1)
    number = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)
    if st.button("Recommend books", type="primary"):
        if int(user_value) not in uid2pos:
            st.info("This User ID is not in the training data. Showing popular books for a new user.")
        else:
            st.success("Personalized recommendations generated.")
        recs = get_recommendations(int(user_value), number)
        if recs.empty:
            st.warning("No eligible recommendations were found.")
        else:
            st.dataframe(recs[[c for c in ["Title", "Author", "Publisher", "Year", "Predicted rating", "Number of ratings"] if c in recs.columns]], use_container_width=True, hide_index=True)

with tab_book:
    st.subheader("Readers who liked this also liked…")
    title_query = st.text_input("Enter part of a book title", placeholder="e.g. Harry Potter")
    number_similar = st.slider("Number of similar books", min_value=5, max_value=20, value=10, key="similar_count")
    if st.button("Find similar books", type="primary"):
        if not title_query.strip():
            st.warning("Please enter a book title.")
        else:
            seed, similar = find_similar_books(title_query.strip(), number_similar)
            if seed is None:
                st.warning("No matching title found in the recommendation catalogue.")
            elif similar.empty:
                st.info(f"Found: {seed['Title']} — {seed['Author']}. No positive-similarity books were found.")
            else:
                st.write(f"**Books similar to:** {seed['Title']} — {seed['Author']}")
                st.dataframe(similar[[c for c in ["Title", "Author", "Publisher", "Year", "Similarity"] if c in similar.columns]], use_container_width=True, hide_index=True)

st.divider()
st.caption("Project 726 | Book Recommendation System | Built with Python, Pandas, Scikit-learn and Streamlit")
