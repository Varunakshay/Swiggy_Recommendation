# app.py
import streamlit as st
import pandas as pd
from recommend import recommend_for_user, load_data, form_query_vector
import joblib

st.set_page_config(page_title="Swiggy Restaurant Recommender", layout="wide")

st.title("Restaurant Recommendation System — Streamlit")
st.markdown("Provide your preferences and get top restaurant suggestions.")

# Load cleaned df for showing results and some option lists
try:
    _, cleaned, encoder = load_data()
except Exception as e:
    st.error("Make sure you ran preprocess.py first and 'data/cleaned_data.csv', 'data/encoded_data.csv', 'data/encoder.pkl' exist.")
    st.stop()

# Sidebar inputs
st.sidebar.header("Your Preferences")
cities = sorted(cleaned['city'].astype(str).unique())
city = st.sidebar.selectbox("City", options=[""] + cities, index=0)
# Build list of unique cuisines
def get_all_cuisines(df):
    s = set()
    for x in df['cuisine'].astype(str):
        for c in x.split(','):
            s.add(c.strip().lower())
    return sorted(list(s))
all_cuisines = get_all_cuisines(cleaned)
selected_cuisines = st.sidebar.multiselect("Preferred cuisine(s) (choose one or more)", options=all_cuisines)
rating = st.sidebar.slider("Minimum rating", min_value=0.0, max_value=5.0, value=3.5, step=0.1)
cost = st.sidebar.number_input("Approx max cost for two (enter 0 to ignore)", min_value=0.0, value=0.0, step=10.0)

top_n = st.sidebar.slider("How many recommendations", 1, 10, 5)

if st.sidebar.button("Get Recommendations"):
    # Prepare user input
    user_input = {
        'city': city if city != "" else None,
        'cuisine': selected_cuisines,
        'rating': rating if rating > 0 else None,
        'cost': cost if cost > 0 else None
    }
    results = recommend_for_user(user_input, top_n=top_n)
    # Optionally filter by rating/cost if user asked as hard constraints
    if cost > 0:
        results = results[results['cost'] <= cost]
    if rating > 0:
        results = results[results['rating'] >= rating]
    st.subheader(f"Top {len(results)} recommendations")
    if results.empty:
        st.info("No recommendations match the hard filters; showing closest matches instead.")
        # fallback: show top N without filters
        results = recommend_for_user(user_input, top_n=top_n)
    # Display results
    for i, row in results.iterrows():
        st.markdown(f"**{row.get('name','Unknown')}** — {row.get('cuisine','-')}  ")
        st.write(f"City: {row.get('city','-')}  | Rating: {row.get('rating','-')}  | Cost: {row.get('cost','-')}")
        if 'address' in row and pd.notna(row['address']):
            st.write(row['address'])
        st.write("---")
