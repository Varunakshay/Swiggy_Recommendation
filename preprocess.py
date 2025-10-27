# preprocess.py
"""
Reads a raw CSV with columns:
['id','name','city','rating','rating_count','cost','cuisine','lic_no','link','address','menu']
Cleans data, drops duplicates/missing, one-hot encodes categorical features (city, cuisine, name optional),
saves cleaned_data.csv, encoded_data.csv, and encoder.pkl
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
import joblib
import os

RAW_CSV = "data/swiggy.csv"   # replace with your actual CSV filename
CLEANED_CSV = "data/cleaned_data.csv"
ENCODED_CSV = "data/encoded_data.csv"
ENCODER_PKL = "data/encoder.pkl"

def load_and_clean(path=RAW_CSV):
    df = pd.read_csv(path)
    # Keep only expected columns if exist
    expected = ['id','name','city','rating','rating_count','cost','cuisine','lic_no','link','address','menu']
    # keep intersection
    df = df[[c for c in expected if c in df.columns]].copy()

    # Drop exact duplicates
    df.drop_duplicates(inplace=True)

    # Basic missing handling: drop rows missing crucial fields
    df = df.dropna(subset=['name','city','rating','cost','cuisine'])

    # Convert rating, cost to numeric
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df['cost'] = pd.to_numeric(df['cost'], errors='coerce')
    df['rating_count'] = pd.to_numeric(df.get('rating_count', pd.Series(np.nan)), errors='coerce')

    # Fill missing numeric with median
    df['rating'].fillna(df['rating'].median(), inplace=True)
    if 'rating_count' in df.columns:
        df['rating_count'].fillna(df['rating_count'].median(), inplace=True)
    df['cost'].fillna(df['cost'].median(), inplace=True)

    # Reset index to ensure index alignment with encoded data
    df.reset_index(drop=True, inplace=True)
    return df

def encode_and_save(df):
    # Decide the categorical columns to encode: city and cuisine. 
    # Cuisine can be a comma-separated list; we'll create multi-hot for cuisines.
    df2 = df.copy()

    # Expand cuisine into list (if string of multiple cuisines separated by commas)
    df2['cuisine_list'] = df2['cuisine'].astype(str).apply(lambda s: [x.strip().lower() for x in s.split(',')])

    # Create multi-hot columns for cuisines
    all_cuisines = sorted({c for lst in df2['cuisine_list'] for c in lst})
    for c in all_cuisines:
        df2[f'cuisine__{c}'] = df2['cuisine_list'].apply(lambda lst: 1 if c in lst else 0)

    # One-hot encode city
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    cities = df2[['city']].astype(str)
    city_encoded = encoder.fit_transform(cities)
    city_cols = [f'city__{c}' for c in encoder.categories_[0]]
    city_df = pd.DataFrame(city_encoded, columns=city_cols, index=df2.index)

    # Choose features for recommendation: rating, rating_count (if present), cost + city one-hot + cuisine multi-hot
    features = ['rating', 'cost']
    if 'rating_count' in df2.columns:
        features.append('rating_count')

    encoded = pd.concat([df2[features].reset_index(drop=True), city_df.reset_index(drop=True),
                         df2[[col for col in df2.columns if col.startswith('cuisine__')]].reset_index(drop=True)], axis=1)

    # Save encoder and encoded csv
    os.makedirs('data', exist_ok=True)
    df2.drop(columns=['cuisine_list'], inplace=True)
    df2.to_csv(CLEANED_CSV, index=False)
    encoded.to_csv(ENCODED_CSV, index=False)
    joblib.dump(encoder, ENCODER_PKL)

    print(f"Saved cleaned: {CLEANED_CSV}, encoded: {ENCODED_CSV}, encoder: {ENCODER_PKL}")
    return encoded, encoder

if __name__ == "__main__":
    print("Loading and cleaning raw CSV...")
    df = load_and_clean()
    print(f"Rows after cleaning: {len(df)}")
    print("Encoding and saving...")
    encode_and_save(df)
