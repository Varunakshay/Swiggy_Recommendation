# recommend.py
"""
Functions to compute similarity-based recommendations using cosine similarity on the encoded matrix.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

ENCODED_CSV = "data/encoded_data.csv"
CLEANED_CSV = "data/cleaned_data.csv"
ENCODER_PKL = "data/encoder.pkl"

def load_data():
    encoded = pd.read_csv(ENCODED_CSV)
    cleaned = pd.read_csv(CLEANED_CSV)
    encoder = joblib.load(ENCODER_PKL)
    return encoded, cleaned, encoder

def build_similarity_matrix(encoded_df):
    mat = encoded_df.values
    sim = cosine_similarity(mat)
    return sim

def recommend_by_index(idx, sim_matrix, top_n=5):
    # Returns top N indices (excluding itself)
    scores = sim_matrix[idx]
    # get indices sorted by similarity (descending)
    sorted_idx = np.argsort(scores)[::-1]
    # exclude the query itself
    sorted_idx = [i for i in sorted_idx if i != idx]
    return sorted_idx[:top_n]

# Utility: form input vector from user preferences
def form_query_vector(user_input, encoder, encoded_df):
    """
    user_input: dict with keys: city (string), cuisine (list of strings), rating (float or None),
                cost (float or None), rating_count (optional)
    encoder: OneHotEncoder fitted on city
    encoded_df: the encoded dataframe columns and order

    Returns: 1D numpy vector matching encoded_df.columns
    """
    cols = list(encoded_df.columns)
    vec = pd.Series(0, index=cols, dtype=float)

    # numerical features
    if 'rating' in cols:
        vec['rating'] = float(user_input.get('rating', encoded_df['rating'].median()))
    if 'cost' in cols:
        vec['cost'] = float(user_input.get('cost', encoded_df['cost'].median()))
    if 'rating_count' in cols and user_input.get('rating_count') is not None:
        vec['rating_count'] = float(user_input.get('rating_count', encoded_df['rating_count'].median()))

    # city one-hot — encoder categories order used in preprocess
    city = user_input.get('city', None)
    if city is not None:
        city_arr = encoder.transform([[city]])[0]  # handle_unknown='ignore' set earlier
        city_cols = [c for c in cols if c.startswith('city__')]
        # encoder.categories_[0] order corresponds to city_cols order
        for i, col in enumerate(city_cols):
            vec[col] = city_arr[i]

    # cuisine multi-hot
    cuisines = user_input.get('cuisine', [])
    cuisines = [c.strip().lower() for c in cuisines]
    for c in cuisines:
        colname = f'cuisine__{c}'
        if colname in vec.index:
            vec[colname] = 1

    return vec.values.reshape(1, -1)

def recommend_for_user(user_input, top_n=5):
    encoded, cleaned, encoder = load_data()
    sim = build_similarity_matrix(encoded)
    # Create query vector and compute similarity with existing rows
    qv = form_query_vector(user_input, encoder, encoded)
    from sklearn.metrics.pairwise import cosine_similarity
    scores = cosine_similarity(qv, encoded.values)[0]
    # get top indices
    top_idx = np.argsort(scores)[::-1][:top_n]
    return cleaned.iloc[top_idx].reset_index(drop=True)
