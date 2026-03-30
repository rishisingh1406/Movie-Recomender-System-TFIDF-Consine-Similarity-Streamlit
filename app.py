import streamlit as st
import pandas as pd
import pickle
import re
from sklearn.metrics.pairwise import cosine_similarity
import streamlit_shadcn_ui as ui

st.set_page_config(page_title="Movie Recommender", layout="wide")

def get_high_res_poster(url):
    if pd.isna(url) or url == "":
        return "https://via.placeholder.com/500x750?text=No+Poster"
    return re.sub(r'._V1_.*?.jpg', '._V1_.jpg', url)

def clean_text(text):
    return re.sub(r'[^\w\s]', '', text.lower().strip())

@st.cache_resource
def load_trained_model():
    try:
        with open('recomender_system.pkl', 'rb') as f:
            data = pickle.load(f)
        return data['df'], data['tfidf_matrix']
    except FileNotFoundError:
        return None, None

df, tfidf_matrix = load_trained_model()

if df is None:
    st.error("Model file not found. Please run the data preparation script first!")
    st.stop()

def get_recommendations(movie_title):
    search_term = clean_text(movie_title)
    match = df[df['Series_Title_Cleaned'].str.contains(search_term, na=False)]
    if match.empty:
        return None
    idx = match.index[0]
    query_vec = tfidf_matrix[idx]
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    related_indices = scores.argsort()[-11:-1][::-1]
    return df.iloc[related_indices]



col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.markdown("<h1 style='text-align: center;'> Movie Recommender</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'> Get recomendation of 10 similar movies </p>", unsafe_allow_html=True)
    
    with st.form(key='search_form'):
        query = st.text_input("Enter a movie name:", placeholder="e.g. Inception, Avatar...")
        
        submit_col1, submit_col2, submit_col3 = st.columns([1, 1, 1])
        with submit_col2:
            submit_button = st.form_submit_button(label='Search Recommendations')


if submit_button and query:
    with st.spinner('Analyzing plots and fetching posters...'):
        results = get_recommendations(query)
    
    if results is not None:
        st.write("---")
        st.subheader(f"Because you liked '{query}':")
        
        rows = len(results) // 5 + (1 if len(results) % 5 > 0 else 0)
        for r in range(rows):
            cols = st.columns(5)
            for c in range(5):
                idx = r * 5 + c
                if idx < len(results):
                    row = results.iloc[idx]
                    with cols[c]:
                        st.image(get_high_res_poster(row['Poster_Link']), use_container_width=True)
                        ui.metric_card(
                            title=row['Series_Title'][:25], 
                            content=f" {row['IMDB_Rating']}", 
                            description=f"{row['Released_Year']} | {row['Genre'].split(',')[0]}", 
                            key=f"rec_{idx}"
                        )
    else:
        st.warning("Movie not found in database. Try another title!")

elif not query:
    # Landing Page: Trending/Random selection 
    st.divider()
    st.subheader("Discover Something New")
    random_picks = df.sample(10)
    
    # Display random picks in two rows of 5
    for i in range(2):
        cols = st.columns(5)
        for j in range(5):
            idx = i * 5 + j
            row = random_picks.iloc[idx]
            with cols[j]:
                st.image(get_high_res_poster(row['Poster_Link']), use_container_width=True)
                st.caption(f"**{row['Series_Title']}** ({row['Released_Year']})")