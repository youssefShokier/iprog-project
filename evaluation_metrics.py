import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error, mean_absolute_error, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

# Load data
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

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

# Binary classification metrics for like/dislike (threshold = 4.0)
actual_binary = (actual_ratings >= 4.0).astype(int)
predicted_binary = (predicted_ratings_flat >= 4.0).astype(int)

precision_value = precision_score(actual_binary, predicted_binary, zero_division=0)
recall_value = recall_score(actual_binary, predicted_binary, zero_division=0)
f1_value = f1_score(actual_binary, predicted_binary, zero_division=0)

print("Collaborative Filtering Evaluation Metrics:")
print(f"RMSE: {rmse_value:.4f}")
print(f"MAE: {mae_value:.4f}")
print(f"Precision: {precision_value:.4f}")
print(f"Recall: {recall_value:.4f}")
print(f"F1-Score: {f1_value:.4f}")

# Content-based evaluation (simpler - using cosine similarity accuracy)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies["genres"] = movies["genres"].str.replace("|", " ")
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# For content-based, we can evaluate how well it predicts ratings based on genre similarity
# This is a simplified evaluation
indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()

def get_content_predictions(user_id, movie_id):
    # Simplified: predict based on user's average rating for similar genres
    user_ratings = ratings[ratings['userId'] == user_id]
    if user_ratings.empty:
        return ratings['rating'].mean()

    movie_genres = movies[movies['movieId'] == movie_id]['genres'].values[0]
    similar_movies = []
    for idx, row in movies.iterrows():
        if movie_id != row['movieId']:
            sim = cosine_sim[movies[movies['movieId'] == movie_id].index[0], idx]
            if sim > 0.5:  # threshold for similarity
                similar_movies.append(row['movieId'])

    similar_ratings = user_ratings[user_ratings['movieId'].isin(similar_movies)]
    if not similar_ratings.empty:
        return similar_ratings['rating'].mean()
    else:
        return user_ratings['rating'].mean()

# Sample evaluation for content-based (small sample due to computation)
test_ratings = ratings.sample(100, random_state=42)
content_predictions = []
for _, row in test_ratings.iterrows():
    pred = get_content_predictions(row['userId'], row['movieId'])
    content_predictions.append(pred)

content_rmse = np.sqrt(mean_squared_error(test_ratings['rating'], content_predictions))
content_mae = mean_absolute_error(test_ratings['rating'], content_predictions)

print("\nContent-Based Filtering Evaluation Metrics (Sample):")
print(f"RMSE: {content_rmse:.4f}")
print(f"MAE: {content_mae:.4f}")

# Hybrid evaluation (weighted average)
hybrid_predictions = 0.5 * predicted_ratings_flat + 0.5 * np.array([get_content_predictions(uid, mid) for uid, mid in zip(test_ratings['userId'], test_ratings['movieId'])])
hybrid_rmse = np.sqrt(mean_squared_error(test_ratings['rating'], hybrid_predictions))
hybrid_mae = mean_absolute_error(test_ratings['rating'], hybrid_predictions)

print("\nHybrid Model Evaluation Metrics (Sample):")
print(f"RMSE: {hybrid_rmse:.4f}")
print(f"MAE: {hybrid_mae:.4f}")