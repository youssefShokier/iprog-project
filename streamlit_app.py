import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="🎬 Advanced Movie Recommendation System",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .recommendation-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🎬 Advanced Movie Recommendation System</h1>', unsafe_allow_html=True)

# ==========================================
# LOAD PREPROCESSED DATA
# ==========================================

def generate_user_profiles(movies_df: pd.DataFrame, ratings_df: pd.DataFrame) -> pd.DataFrame:
    genre_columns = [col for col in movies_df.columns if col not in ['movieId', 'title', 'genres', 'genres_list', 'year']]
    ratings_with_genres = ratings_df.merge(movies_df[['movieId'] + genre_columns], on='movieId', how='left')
    user_genre_preferences = ratings_with_genres.groupby('userId')[genre_columns].sum()

    def top_genres_for_user(row):
        sorted_genres = row.sort_values(ascending=False)
        top = [genre for genre, value in sorted_genres.items() if value > 0]
        return ", ".join(top[:3]) if top else "Unknown"

    user_profiles = ratings_df.groupby('userId')['rating'].agg(
        rating_count='count',
        average_rating='mean',
        rating_std='std'
    ).fillna(0).reset_index()
    user_profiles['top_genres'] = user_genre_preferences.apply(top_genres_for_user, axis=1).values
    user_profiles['average_rating'] = user_profiles['average_rating'].round(3)
    user_profiles['rating_std'] = user_profiles['rating_std'].round(3)
    return user_profiles

@st.cache_data
def load_preprocessed_data():
    """Load preprocessed data"""
    try:
        # Run preprocessing script and capture output
        import subprocess
        import sys
        subprocess.run([sys.executable, "data_preprocessing.py"], capture_output=True, text=True, cwd=".")

        # Load the processed data
        movies = pd.read_csv("movies.csv")
        ratings = pd.read_csv("ratings.csv")

        if os.path.exists("users.csv"):
            users = pd.read_csv("users.csv")
        else:
            users = generate_user_profiles(movies, ratings)

        # Apply preprocessing if not already done
        if 'year' not in movies.columns:
            import re
            def extract_year(title):
                match = re.search(r'\((\d{4})\)', title)
                return int(match.group(1)) if match else None
            movies['year'] = movies['title'].apply(extract_year)

        if 'genres_list' not in movies.columns:
            movies['genres_list'] = movies['genres'].str.split('|')

        return movies, ratings, users
    except:
        # Fallback to basic loading with preprocessing
        movies = pd.read_csv("movies.csv")
        ratings = pd.read_csv("ratings.csv")

        # Basic preprocessing
        movies.dropna(inplace=True)
        ratings.dropna(inplace=True)
        movies["title"] = movies["title"].astype(str)

        # Extract year
        import re
        def extract_year(title):
            match = re.search(r'\((\d{4})\)', title)
            return int(match.group(1)) if match else None
        movies['year'] = movies['title'].apply(extract_year)

        movies['genres_list'] = movies['genres'].str.split('|')
        users = generate_user_profiles(movies, ratings)

        return movies, ratings, users

movies, ratings, users = load_preprocessed_data()


# ==========================================
# CONTENT-BASED FILTERING
# ==========================================

movies["genres"] = movies["genres"].str.replace("|", " ")

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(movies["genres"])

cosine_sim = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)

indices = pd.Series(
    movies.index,
    index=movies["title"]
).drop_duplicates()


def get_content_recommendations(title, top_n=10):

    idx = indices[title]

    sim_scores = list(
        enumerate(cosine_sim[idx])
    )

    sim_scores = sorted(
        sim_scores,
        key=lambda x: x[1],
        reverse=True
    )

    sim_scores = sim_scores[1:top_n + 1]

    movie_indices = [i[0] for i in sim_scores]

    recommendations = movies.iloc[
        movie_indices
    ][["movieId", "title", "genres"]].copy()

    recommendations["similarity_score"] = [
        round(score[1], 3)
        for score in sim_scores
    ]

    return recommendations


# ==========================================
# COLLABORATIVE FILTERING (Simplified)
# ==========================================

# Create user-item matrix
user_item_matrix = ratings.pivot_table(
    index='userId',
    columns='movieId',
    values='rating',
    fill_value=0
)

# Train SVD model
svd = TruncatedSVD(n_components=50, random_state=42)
user_factors = svd.fit_transform(user_item_matrix)
item_factors = svd.components_.T

# Calculate predicted ratings
predicted_ratings = np.dot(user_factors, item_factors.T)

# Evaluate the model
mask = user_item_matrix.values > 0
actual_ratings = user_item_matrix.values[mask]
predicted_ratings_flat = predicted_ratings[mask]

rmse_value = np.sqrt(mean_squared_error(actual_ratings, predicted_ratings_flat))
mae_value = mean_absolute_error(actual_ratings, predicted_ratings_flat)


def get_collaborative_recommendations(user_id, top_n=10):
    """Collaborative filtering recommendations using SVD"""
    if user_id not in user_item_matrix.index:
        # New user - return popular movies
        popular_movies = ratings.groupby('movieId')['rating'].agg(['count', 'mean'])
        popular_movies = popular_movies[popular_movies['count'] >= 10].sort_values('mean', ascending=False)
        top_movies = popular_movies.head(top_n).index

        recommendations = []
        for movie_id in top_movies:
            movie_data = movies[movies['movieId'] == movie_id]
            if not movie_data.empty:
                recommendations.append({
                    'movieId': movie_id,
                    'title': movie_data['title'].values[0],
                    'genres': movie_data['genres'].values[0] if 'genres' in movie_data.columns else 'Unknown',
                    'predicted_rating': popular_movies.loc[movie_id, 'mean']
                })
        return pd.DataFrame(recommendations)

    # Get user index
    user_idx = user_item_matrix.index.get_loc(user_id)

    # Get predicted ratings for user
    user_predictions = predicted_ratings[user_idx]

    # Sort movies by predicted rating (excluding already rated movies)
    user_rated_movies = user_item_matrix.loc[user_id][user_item_matrix.loc[user_id] > 0].index
    movie_indices = user_item_matrix.columns

    recommendations = []
    for movie_id, pred_rating in zip(movie_indices, user_predictions):
        if movie_id not in user_rated_movies:
            movie_data = movies[movies['movieId'] == movie_id]
            if not movie_data.empty:
                recommendations.append({
                    'movieId': movie_id,
                    'title': movie_data['title'].values[0],
                    'genres': movie_data['genres'].values[0] if 'genres' in movie_data.columns else 'Unknown',
                    'predicted_rating': pred_rating
                })

    # Sort by predicted rating
    recommendations.sort(key=lambda x: x['predicted_rating'], reverse=True)

    return pd.DataFrame(recommendations[:top_n])


# ==========================================
# HYBRID MODEL
# ==========================================

def get_hybrid_recommendations(user_id, title, top_n=10):
    """Hybrid recommendations combining content and collaborative filtering"""
    idx = indices[title]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n + 20]  # Get more for filtering

    movie_indices = [i[0] for i in sim_scores]
    recommendations = movies.iloc[movie_indices][["movieId", "title", "genres"]].copy()

    # Content scores
    recommendations["content_score"] = [score[1] for score in sim_scores]

    # Collaborative scores
    collaborative_scores = []
    for movie_id in recommendations["movieId"]:
        if user_id in user_item_matrix.index:
            user_idx = user_item_matrix.index.get_loc(user_id)
            movie_idx = user_item_matrix.columns.get_loc(movie_id) if movie_id in user_item_matrix.columns else -1
            if movie_idx >= 0:
                pred_rating = predicted_ratings[user_idx, movie_idx]
            else:
                pred_rating = ratings[ratings['movieId'] == movie_id]['rating'].mean() if len(ratings[ratings['movieId'] == movie_id]) > 0 else 3.0
        else:
            # New user
            pred_rating = ratings[ratings['movieId'] == movie_id]['rating'].mean() if len(ratings[ratings['movieId'] == movie_id]) > 0 else 3.0

        collaborative_scores.append(pred_rating)

    recommendations["collaborative_score"] = collaborative_scores

    # Normalize scores
    scaler = MinMaxScaler()
    recommendations["content_score"] = scaler.fit_transform(recommendations[["content_score"]])
    recommendations["collaborative_score"] = scaler.fit_transform(recommendations[["collaborative_score"]])

    # Hybrid score
    recommendations["hybrid_score"] = (
        0.5 * recommendations["content_score"] +
        0.5 * recommendations["collaborative_score"]
    )

    recommendations = recommendations.sort_values(by="hybrid_score", ascending=False)

    recommendations["hybrid_score"] = recommendations["hybrid_score"].round(3)

    return recommendations[["title", "genres", "content_score", "collaborative_score", "hybrid_score"]].head(top_n)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header("🎥 Recommendation Settings")

# Data Statistics
st.sidebar.subheader("📊 Data Statistics")
col1, col2, col3 = st.sidebar.columns(3)
with col1:
    st.metric("Movies", f"{len(movies):,}")
with col2:
    st.metric("Users", f"{len(ratings['userId'].unique()):,}")
with col3:
    st.metric("Ratings", f"{len(ratings):,}")

st.sidebar.divider()

# Movie Selection
st.sidebar.subheader("🎬 Select Movie")
movie_list = sorted(movies["title"].dropna().unique())
selected_movie = st.sidebar.selectbox(
    "Select a movie for similar recommendations",
    movie_list,
    help="This will find movies similar to your selection"
)

# User Selection
st.sidebar.subheader("👤 User Settings")
user_id = st.sidebar.number_input(
    "Enter User ID",
    min_value=1,
    max_value=int(ratings['userId'].max()),
    value=1,
    help="User ID for personalized recommendations"
)

# Number of Recommendations
top_n = st.sidebar.slider(
    "Number of Recommendations",
    min_value=5,
    max_value=20,
    value=10,
    step=1
)

# Advanced Options
st.sidebar.subheader("⚙️ Advanced Options")
show_details = st.sidebar.checkbox("Show detailed view", value=True)
show_visualizations = st.sidebar.checkbox("Show visualizations", value=True)

# Generate Button
recommend_button = st.sidebar.button("🚀 Get Recommendations", type="primary", use_container_width=True)


# ==========================================
# GENERATE RECOMMENDATIONS
# ==========================================

if recommend_button:

    # Display selected movie info
    selected_movie_data = movies[movies['title'] == selected_movie].iloc[0]
    st.header(f"🎯 Recommendations based on: **{selected_movie}**")

    col1, col2, col3 = st.columns(3)
    with col1:
        year = selected_movie_data.get('year', 'Unknown')
        st.info(f"**Year:** {year}")
    with col2:
        genres_str = selected_movie_data.get('genres', 'Unknown')
        if isinstance(genres_str, str):
            st.info(f"**Genres:** {genres_str}")
        else:
            st.info("**Genres:** Unknown")
    with col3:
        user_profile = users[users['userId'] == user_id]
        if not user_profile.empty:
            profile = user_profile.iloc[0]
            st.info(f"**Ratings:** {int(profile['rating_count'])}")
            st.info(f"**Avg Rating:** {profile['average_rating']:.2f}")
            top_genres = profile.get('top_genres', 'Unknown')
            st.info(f"**Top Genres:** {top_genres}")
        else:
            user_ratings_count = len(ratings[ratings['userId'] == user_id])
            st.info(f"**User Ratings:** {user_ratings_count}")

    st.divider()

    # ======================================
    # CONTENT-BASED
    # ======================================

    with st.container():
        st.subheader("🎭 Content-Based Recommendations")

        content_results = get_content_recommendations(selected_movie, top_n)

        if show_details:
            st.dataframe(
                content_results,
                use_container_width=True,
                column_config={
                    "movieId": st.column_config.NumberColumn("Movie ID"),
                    "title": st.column_config.TextColumn("Movie Title", width="large"),
                    "genres": st.column_config.TextColumn("Genres"),
                    "similarity_score": st.column_config.NumberColumn("Similarity Score", format="%.3f")
                }
            )
        else:
            for _, movie in content_results.iterrows():
                st.markdown(f"""
                <div class="recommendation-card">
                    <h4>{movie['title']}</h4>
                    <p><strong>Genres:</strong> {movie['genres']}</p>
                    <p><strong>Similarity Score:</strong> {movie['similarity_score']:.3f}</p>
                </div>
                """, unsafe_allow_html=True)

        st.info("These recommendations are based on genre similarity and movie content.")

    # ======================================
    # COLLABORATIVE FILTERING
    # ======================================

    with st.container():
        st.subheader("👥 Collaborative Filtering Recommendations")

        collab_results = get_collaborative_recommendations(user_id, top_n)

        if show_details:
            st.dataframe(
                collab_results,
                use_container_width=True,
                column_config={
                    "movieId": st.column_config.NumberColumn("Movie ID"),
                    "title": st.column_config.TextColumn("Movie Title", width="large"),
                    "genres": st.column_config.TextColumn("Genres"),
                    "predicted_rating": st.column_config.NumberColumn("Predicted Rating", format="%.2f")
                }
            )
        else:
            for _, movie in collab_results.iterrows():
                st.markdown(f"""
                <div class="recommendation-card">
                    <h4>{movie['title']}</h4>
                    <p><strong>Genres:</strong> {movie['genres']}</p>
                    <p><strong>Predicted Rating:</strong> {movie['predicted_rating']:.2f} ⭐</p>
                </div>
                """, unsafe_allow_html=True)

        st.info("These recommendations are based on similar users' ratings and behavior.")

    # ======================================
    # HYBRID RECOMMENDATIONS
    # ======================================

    with st.container():
        st.subheader("🔥 Hybrid Recommendations (Best)")

        hybrid_results = get_hybrid_recommendations(user_id, selected_movie, top_n)

        if show_details:
            st.dataframe(
                hybrid_results,
                use_container_width=True,
                column_config={
                    "title": st.column_config.TextColumn("Movie Title", width="large"),
                    "genres": st.column_config.TextColumn("Genres"),
                    "content_score": st.column_config.NumberColumn("Content Score", format="%.3f"),
                    "collaborative_score": st.column_config.NumberColumn("Collaborative Score", format="%.3f"),
                    "hybrid_score": st.column_config.NumberColumn("Hybrid Score", format="%.3f")
                }
            )
        else:
            for _, movie in hybrid_results.iterrows():
                st.markdown(f"""
                <div class="recommendation-card">
                    <h4>{movie['title']}</h4>
                    <p><strong>Genres:</strong> {movie['genres']}</p>
                    <p><strong>Final Score:</strong> {movie['hybrid_score']:.3f} 🎯</p>
                </div>
                """, unsafe_allow_html=True)

        st.success("Hybrid recommendations combine both approaches for the best results!")

    # ======================================
    # MODEL EVALUATION
    # ======================================

    if show_visualizations:
        st.header("📊 Model Evaluation")

        # Binary classification metrics for rating prediction
        actual_binary = (actual_ratings >= 4.0).astype(int)
        predicted_binary = (predicted_ratings_flat >= 4.0).astype(int)

        precision_value = precision_score(actual_binary, predicted_binary, zero_division=0)
        recall_value = recall_score(actual_binary, predicted_binary, zero_division=0)
        f1_value = f1_score(actual_binary, predicted_binary, zero_division=0)

        evaluation_df = pd.DataFrame({
            "Metric": ["RMSE", "MAE", "Precision", "Recall", "F1-Score"],
            "Collaborative": [
                round(rmse_value, 3),
                round(mae_value, 3),
                round(precision_value, 3),
                round(recall_value, 3),
                round(f1_value, 3)
            ]
        })

        st.subheader("📈 Collaborative Filtering Evaluation")
        st.dataframe(evaluation_df, use_container_width=True)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📈 RMSE")
            fig, ax = plt.subplots(figsize=(8, 4))
            bars = ax.bar(["Collaborative"], [round(rmse_value, 3)], color=['#4ECDC4'])
            ax.set_ylabel("RMSE")
            ax.set_title("Collaborative RMSE")
            ax.tick_params(axis='x', rotation=0)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom')
            st.pyplot(fig)

        with col2:
            st.subheader("📉 MAE")
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            bars2 = ax2.bar(["Collaborative"], [round(mae_value, 3)], color=['#45B7D1'])
            ax2.set_ylabel("MAE")
            ax2.set_title("Collaborative MAE")
            ax2.tick_params(axis='x', rotation=0)
            for bar in bars2:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom')
            st.pyplot(fig2)

    # ======================================
    # EXPLANATION
    # ======================================

    with st.expander("🧠 How the System Works", expanded=False):
        st.write(f"""
        ### 🎭 Content-Based Filtering
        Finds movies similar to:
        **{selected_movie}**
        based on:
        - Genres
        - Other movie features

        ### 👥 Collaborative Filtering
        Analyzes users with similar tastes and ratings to user **{user_id}**

        ### 🔥 Hybrid Recommendation
        Combines both methods for higher recommendation accuracy.
        """)

else:
    # Welcome message
    st.info("👈 Select a movie and enter a user ID, then click 'Get Recommendations' to start!")

    # General Statistics
    st.header("📈 System Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Movies", f"{len(movies):,}")
    with col2:
        st.metric("Total Users", f"{len(ratings['userId'].unique()):,}")
    with col3:
        st.metric("Total Ratings", f"{len(ratings):,}")
    with col4:
        avg_rating = ratings['rating'].mean()
        st.metric("Average Rating", f"{avg_rating:.2f} ⭐")

    # Rating Distribution
    if show_visualizations:
        st.subheader("📊 Rating Distribution")
        fig, ax = plt.subplots(figsize=(10, 4))
        ratings['rating'].value_counts().sort_index().plot(kind='bar', ax=ax, color='#4ECDC4')
        ax.set_xlabel("Rating")
        ax.set_ylabel("Number of Ratings")
        ax.set_title("Distribution of Movie Ratings")
        st.pyplot(fig) 