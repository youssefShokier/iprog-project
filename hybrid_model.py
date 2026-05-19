import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler

from content_based import (
    movies,
    cosine_sim,
    indices
)

from collaborative import model


def hybrid_recommendation(user_id, title, top_n=10):

    idx = indices[title]

    sim_scores = list(enumerate(cosine_sim[idx]))

    sim_scores = sorted(
        sim_scores,
        key=lambda x: x[1],
        reverse=True
    )

    sim_scores = sim_scores[1:top_n+20]

    movie_indices = [i[0] for i in sim_scores]

    recommendations = movies.iloc[movie_indices][
        ["movieId", "title"]
    ].copy()

    # Content Scores
    content_scores = [score[1] for score in sim_scores]

    recommendations["content_score"] = content_scores

    # Collaborative Scores
    collaborative_scores = []

    for movie_id in recommendations["movieId"]:

        pred = model.predict(user_id, movie_id)

        collaborative_scores.append(pred.est)

    recommendations["collaborative_score"] = collaborative_scores

    # Normalize Scores
    scaler = MinMaxScaler()

    recommendations["content_score"] = scaler.fit_transform(
        recommendations[["content_score"]]
    )

    recommendations["collaborative_score"] = scaler.fit_transform(
        recommendations[["collaborative_score"]]
    )

    # Hybrid Score
    alpha = 0.5

    recommendations["hybrid_score"] = (
        alpha * recommendations["content_score"] +
        (1 - alpha) * recommendations["collaborative_score"]
    )

    recommendations = recommendations.sort_values(
        by="hybrid_score",
        ascending=False
    )

    return recommendations[
        ["title", "hybrid_score"]
    ].head(top_n)


# اختبار
print(hybrid_recommendation(1, "Toy Story (1995)"))